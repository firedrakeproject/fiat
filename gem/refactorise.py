"""Data structures and algorithms for generic expansion and
refactorisation."""

from collections import Counter, OrderedDict, defaultdict, namedtuple
from functools import singledispatch
from itertools import product
from sys import intern

import numpy

from gem.node import Memoizer, MemoizerArg, traversal
from gem.gem import (Node, Conditional, Delta, IndexSum, Zero, Product, Sum,
                     Indexed, ListTensor, VariableIndex, one, MathFunction)
from gem.optimise import (delta_substitution, filtered_replace_indices,
                          is_linear_map, remove_componenttensors,
                          replace_unit_vectors, sum_factorise, traverse_product,
                          traverse_sum, unroll_indexsum, make_rename_map, make_renamer)


# Refactorisation labels

ATOMIC = intern('atomic')
"""Label: the expression need not be broken up into smaller parts"""

COMPOUND = intern('compound')
"""Label: the expression must be broken up into smaller parts"""

OTHER = intern('other')
"""Label: the expression is irrelevant with regards to refactorisation"""


Monomial = namedtuple('Monomial', ['sum_indices', 'atomics', 'rest'])
"""Monomial type, representation of a tensor product with some
distinguished factors (called atomics).

- sum_indices: indices to sum over
- atomics: tuple of expressions classified as ATOMIC
- rest: a single expression classified as OTHER

A :py:class:`Monomial` is a structured description of the expression:

.. code-block:: python

    IndexSum(reduce(Product, atomics, rest), sum_indices)

"""


class MonomialSum(object):
    """Represents a sum of :py:class:`Monomial`s.

    The set of :py:class:`Monomial` summands are represented as a
    mapping from a pair of unordered ``sum_indices`` and unordered
    ``atomics`` to a ``rest`` GEM expression.  This representation
    makes it easier to merge similar monomials.
    """
    def __init__(self):
        # (unordered sum_indices, unordered atomics) -> rest
        self.monomials = defaultdict(Zero)

        # We shall retain ordering for deterministic code generation:
        #
        # (unordered sum_indices, unordered atomics) ->
        #     (ordered sum_indices, ordered atomics)
        self.ordering = OrderedDict()

    def __len__(self):
        return len(self.ordering)

    def add(self, sum_indices, atomics, rest):
        """Updates the :py:class:`MonomialSum` adding a new monomial."""
        sum_indices = tuple(sum_indices)
        sum_indices_set = frozenset(sum_indices)
        # Sum indices cannot have duplicates
        assert len(sum_indices) == len(sum_indices_set)

        atomics = tuple(atomics)
        atomics_set = frozenset(Counter(atomics).items())

        assert isinstance(rest, Node)

        key = (sum_indices_set, atomics_set)
        self.monomials[key] = Sum(self.monomials[key], rest)
        self.ordering.setdefault(key, (sum_indices, atomics))

    def __iter__(self):
        """Iteration yields :py:class:`Monomial` objects"""
        for key, (sum_indices, atomics) in self.ordering.items():
            rest = self.monomials[key]
            yield Monomial(sum_indices, atomics, rest)

    @staticmethod
    def sum(*args):
        """Sum of multiple :py:class:`MonomialSum`s"""
        result = MonomialSum()
        for arg in args:
            assert isinstance(arg, MonomialSum)
            # Optimised implementation: no need to decompose and
            # reconstruct key.
            for key, rest in arg.monomials.items():
                result.monomials[key] = Sum(result.monomials[key], rest)
            for key, value in arg.ordering.items():
                result.ordering.setdefault(key, value)
        return result

    @staticmethod
    def product(*args, **kwargs):
        """Product of multiple :py:class:`MonomialSum`s"""
        rename_map = kwargs.pop('rename_map', None)
        if rename_map is None:
            rename_map = make_rename_map()
        if kwargs:
            raise ValueError("Unrecognised keyword argument: " + kwargs.pop())

        result = MonomialSum()
        for monomials in product(*args):
            renamer = make_renamer(rename_map)
            # Reserve the free indices of each monomial, so that the
            # renamed sum indices of the other monomials differ from them.
            free = dict.fromkeys(i for s, a, r in monomials for factor in (*a, r)
                                 for i in factor.free_indices if i not in s)
            renamer(free)
            sum_indices = []
            atomics = []
            rest = one
            for s, a, r in monomials:
                s_, applier = renamer(s)
                sum_indices.extend(s_)
                atomics.extend(map(applier, a))
                rest = Product(applier(r), rest)
            result.add(sum_indices, atomics, rest)
        return result


class FactorisationError(Exception):
    """Raised when factorisation fails to achieve some desired form."""
    pass


def _cancel_deltas(sum_indices, atomics, rest_factors, index_replacer):
    """IndexSum-Delta cancellation for a monomial under construction.

    ``rest_factors`` are flattened first, which exposes the Deltas that
    expansion has buried inside a product.  Contractions are left unbroken, as
    their indices are bound and ``sum_indices`` does not cover them.

    :arg sum_indices: indices contracted by the monomial
    :arg atomics: the monomial's factors classified as ``ATOMIC``
    :arg rest_factors: the monomial's other factors
    :kwarg index_replacer: MemoizerArg(filtered_replace_indices)

    :returns: rebound (sum_indices, atomics, rest_factors), or the arguments
              as they came if no Delta cancels.
    """
    _, flat_factors = traverse_product(
        Product(*rest_factors), stop_at=lambda expr: isinstance(expr, IndexSum))
    # Derive substitutions from the rest alone. An atomic Delta can
    # otherwise introduce an argument index into the coefficient.
    factors = replace_unit_vectors(sum_indices, flat_factors)
    remaining = list(sum_indices)
    while substitution := delta_substitution(remaining, factors):
        remaining.remove(substitution[0])
        factors = [index_replacer(f, (substitution,)) for f in factors]
        atomics = tuple(index_replacer(a, (substitution,)) for a in atomics)
    if len(remaining) == len(sum_indices):
        return sum_indices, atomics, rest_factors
    return remaining, tuple(a for a in atomics if a != one), factors


def select_entries(expression):
    r"""Write an indexed ListTensor as a sum over its entries.

    .. math::
        [x_0, \dots, x_{n-1}]_i = \sum_{k=0}^{n-1} \delta_{ik} x_k

    Each summand is the product of one entry with the Deltas that select
    it.  The Deltas let argument factorisation break up a ListTensor
    whose entries depend on the arguments in different ways, for example
    through different component selectors.

    Parameters
    ----------
    expression : gem.gem.Indexed
        A ListTensor indexed by its multiindex.

    Returns
    -------
    list
        The nonzero summands.
    """
    tensor, = expression.children
    summands = (Product(Delta(expression.multiindex, zeta), tensor.array[zeta])
                for zeta in numpy.ndindex(tensor.shape))
    return [summand for summand in summands if not isinstance(summand, Zero)]


@singledispatch
def _collect_monomials(expression, self):
    """Refactorises an expression into a sum-of-products form, using
    distributivity rules (i.e. a*(b + c) -> a*b + a*c).  Expansion
    proceeds until all "compound" expressions are broken up.

    :arg expression: a GEM expression to refactorise
    :arg self: function for recursive calls

    :returns: :py:class:`MonomialSum`

    :raises FactorisationError: Failed to break up some "compound"
                                expressions with expansion.
    """
    # Phase 1: Collect and categorise product terms
    def stop_at(expr):
        # Break up compounds only
        return self.classifier(expr) != COMPOUND
    common_indices, terms = traverse_product(expression, stop_at=stop_at)
    common_indices = tuple(common_indices)

    common_atomics = []
    common_others = []
    compounds = []
    for term in terms:
        label = self.classifier(term)
        if label == ATOMIC:
            common_atomics.append(term)
        elif label == COMPOUND:
            compounds.append(term)
        elif label == OTHER:
            common_others.append(term)
        else:
            raise ValueError("Classifier returned illegal value.")
    common_atomics = tuple(common_atomics)

    # Phase 2: Attempt to break up compound terms into summands
    sums = []
    for expr in compounds:
        # Split only the ListTensors indexed by free indices, because
        # IndexSum-Delta cancellation cannot eliminate the Delta of a
        # VariableIndex, such as the facet number.
        if (isinstance(expr, Indexed) and isinstance(expr.children[0], ListTensor)
                and not any(isinstance(i, VariableIndex) for i in expr.multiindex)):
            summands = select_entries(expr)
        else:
            summands = traverse_sum(expr, stop_at=stop_at)
        if len(summands) <= 1 and not isinstance(expr, (Conditional, MathFunction)):
            # Compound term is not an addition, avoid infinite
            # recursion and fail gracefully raising an exception.
            raise FactorisationError(expr)
        # Recurse into each summand, concatenate their results
        sums.append(MonomialSum.sum(*map(self, summands)))

    # Phase 3: Expansion
    #
    # Each element of ``sums`` is a MonomialSum.  Expansion produces a
    # series (representing a sum) of products of monomials.
    result = MonomialSum()
    for s, a, r in MonomialSum.product(*sums, rename_map=self.rename_map):
        renamer = make_renamer(self.rename_map)
        # Reserve the free indices too, so that the renamed sum indices differ from them.
        renamer((*expression.free_indices, *common_indices))
        s_, applier = renamer(s)

        all_indices = common_indices + s_
        atomics = common_atomics + tuple(map(applier, a))

        rest_factors = common_others + [applier(r)]
        all_indices, atomics, rest_factors = _cancel_deltas(
            all_indices, atomics, rest_factors, self.index_replacer)

        # All free indices that appear in atomic terms
        atomic_indices = {index for atomic in atomics
                          for index in atomic.free_indices}

        # Sum indices that appear in atomic terms
        # (will go to the result :py:class:`Monomial`)
        sum_indices = tuple(index for index in all_indices
                            if index in atomic_indices)

        # Sum out the other indices immediately.  This includes the indices
        # on which no factor depends after Delta cancellation.
        rest_indices = tuple(index for index in all_indices
                             if index not in atomic_indices)

        # Not really sum factorisation, but rather just an optimised
        # way of building a product.
        rest = sum_factorise(rest_indices, rest_factors)

        result.add(sum_indices, atomics, rest)
    return result


@_collect_monomials.register(MathFunction)
def _collect_monomials_mathfunction(expression, self):
    name = expression.name
    if name in {"conj", "real", "imag"}:
        # These are allowed to be applied to arguments, and hence must
        # be dealt with specially. Just push the function onto each
        # entry in the monomialsum of the child.
        # NOTE: This presently assumes that the "atomics" part of a
        # MonomialSum are real. This is true for the coffee, tensor,
        # spectral modes: the atomics are indexed tabulation matrices
        # (which are guaranteed real).
        # If the classifier puts (potentially) complex expressions in
        # atomics, then this code needs fixed.
        child_ms, = map(self, expression.children)
        result = MonomialSum()
        for k, v in child_ms.monomials.items():
            # Real Delta factors can be pulled out of conj, real and imag
            # so that delta elimination can remove them.
            _, factors = traverse_product(v, stop_at=lambda e: not isinstance(e, Product))
            deltas = [f for f in factors if isinstance(f, Delta)]
            if deltas:
                v = Product(*(f for f in factors if not isinstance(f, Delta)))
            result.monomials[k] = Product(*deltas, MathFunction(name, v))
        result.ordering = child_ms.ordering.copy()
        return result
    else:
        if self.classifier(expression) == COMPOUND:
            raise FactorisationError(expression)
        return _collect_monomials.dispatch(MathFunction.mro()[1])(expression, self)


@_collect_monomials.register(Conditional)
def _collect_monomials_conditional(expression, self):
    """Refactorises a conditional expression into a sum-of-products form,
    pulling only "atomics" out of conditional expressions.

    :arg expression: a GEM expression to refactorise
    :arg self: function for recursive calls

    :returns: :py:class:`MonomialSum`
    """
    condition, then, else_ = expression.children
    # Recursively refactorise both branches to `MonomialSum`s
    then_ms = self(then)
    else_ms = self(else_)

    result = MonomialSum()
    # For each set of atomics, create a new Conditional node.  Atomics
    # are considered safe to be pulled out of conditionals, but other
    # expressions remain inside conditional branches.
    zero = Zero()
    for k in then_ms.monomials.keys() | else_ms.monomials.keys():
        _then = then_ms.monomials.get(k, zero)
        _else = else_ms.monomials.get(k, zero)
        result.monomials[k] = Conditional(condition, _then, _else)

    # Construct a deterministic ordering
    result.ordering = then_ms.ordering.copy()
    for k, v in else_ms.ordering.items():
        result.ordering.setdefault(k, v)
    return result


def collect_monomials(expressions, classifier, linear_indices=()):
    """Collect expressions as sums of products using a node classifier.

    :arg expressions: GEM expressions to refactorise
    :arg classifier: function labelling nodes ATOMIC, COMPOUND, or OTHER
    :arg linear_indices: argument indices whose linear maps remain atomic
    :returns: one :class:`MonomialSum` per expression

    A sum depending on one argument index is a linear map of that argument.
    Keeping it atomic exposes equivalent test and trial tabulations to sharing.
    Sums involving several arguments are distributed by the ordinary collector.
    """
    expressions = remove_componenttensors(tuple(expressions))
    linear_indices = frozenset(linear_indices)
    if linear_indices:
        original_classifier = classifier

        def classifier(node):
            if is_linear_map(node, linear_indices):
                return ATOMIC
            return original_classifier(node)

    # Get ListTensors out of the way
    must_unroll = []  # indices to unroll
    for node in traversal(expressions):
        if isinstance(node, Indexed):
            child, = node.children
            if isinstance(child, ListTensor) and classifier(node) == COMPOUND:
                must_unroll.extend(node.multiindex)
    if must_unroll:
        must_unroll = set(must_unroll)
        expressions = unroll_indexsum(expressions,
                                      predicate=lambda i: i in must_unroll)
        expressions = remove_componenttensors(expressions)

    # Finally, refactorise expressions
    mapper = Memoizer(_collect_monomials)
    mapper.classifier = classifier
    mapper.rename_map = make_rename_map()
    mapper.index_replacer = MemoizerArg(filtered_replace_indices)
    return list(map(mapper, expressions))
