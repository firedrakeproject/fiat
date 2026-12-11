"""A set of routines implementing various transformations on GEM
expressions."""

from collections import Counter, OrderedDict, defaultdict
from functools import lru_cache, singledispatch, partial
from itertools import chain, combinations, permutations, zip_longest
from math import prod
from numbers import Integral
import math

import numpy

from gem.cost import estimate_cost, index_space_literal
from gem.utils import groupby
from gem.node import (Memoizer, MemoizerArg, reuse_if_untouched,
                      reuse_if_untouched_arg, traversal, traversal_children)
from gem.gem import (Node, Failure, Identity, Constant, Literal, Zero,
                     Product, Sum, Comparison, Conditional, Division,
                     Index, JaggedIndex, VariableIndex, Indexed, FlexiblyIndexed,
                     IndexSum, ComponentTensor, ListTensor, Delta,
                     jagged_lattice, partial_indexed, one)


@singledispatch
def literal_rounding(node, self):
    """Perform FFC rounding of FIAT tabulation matrices on the literals of
    a GEM expression.

    :arg node: root of the expression
    :arg self: function for recursive calls
    """
    raise AssertionError("cannot handle type %s" % type(node))


literal_rounding.register(Node)(reuse_if_untouched)


@literal_rounding.register(Literal)
def literal_rounding_literal(node, self):
    table = node.array
    epsilon = self.epsilon
    # Mimic the rounding applied at COFFEE formatting, which in turn
    # mimics FFC formatting.
    one_decimal = numpy.asarray(numpy.round(table, 1))
    one_decimal[numpy.logical_not(one_decimal)] = 0  # no minus zeros
    return Literal(numpy.where(abs(table - one_decimal) < epsilon, one_decimal, table))


def ffc_rounding(expression, epsilon):
    """Perform FFC rounding of FIAT tabulation matrices on the literals of
    a GEM expression.

    :arg expression: GEM expression
    :arg epsilon: tolerance limit for rounding
    """
    mapper = Memoizer(literal_rounding)
    mapper.epsilon = epsilon
    return mapper(expression)


@singledispatch
def _replace_division(node, self):
    """Replace division with multiplication

    :param node: root of expression
    :param self: function for recursive calls
    """
    raise AssertionError("cannot handle type %s" % type(node))


_replace_division.register(Node)(reuse_if_untouched)


@_replace_division.register(Division)
def _replace_division_division(node, self):
    a, b = node.children
    return Product(self(a), Division(one, self(b)))


def replace_division(expressions):
    """Replace divisions with multiplications in expressions"""
    mapper = Memoizer(_replace_division)
    return list(map(mapper, expressions))


@singledispatch
def replace_indices(node, self, subst):
    """Replace free indices in a GEM expression.

    :arg node: root of the expression
    :arg self: function for recursive calls
    :arg subst: tuple of pairs; each pair is a substitution
                rule with a free index to replace and an index to
                replace with.
    """
    raise AssertionError("cannot handle type %s" % type(node))


replace_indices.register(Node)(reuse_if_untouched_arg)


def _replace_indices_atomic(i, self, subst):
    if isinstance(i, VariableIndex):
        new_expr = self(i.expression, subst)
        if new_expr == i.expression:
            return i
        # A variable index that substitution has made constant is a fixed
        # index, and folding it lets the lookup itself be evaluated.
        if isinstance(new_expr, Literal) and not new_expr.shape:
            return int(new_expr.array)
        return VariableIndex(new_expr)
    else:
        substitute = dict(subst)
        return substitute.get(i, i)


@replace_indices.register(Delta)
def replace_indices_delta(node, self, subst):
    i = _replace_indices_atomic(node.i, self, subst)
    j = _replace_indices_atomic(node.j, self, subst)
    if i == node.i and j == node.j:
        return node
    else:
        return Delta(i, j)


@replace_indices.register(Indexed)
def replace_indices_indexed(node, self, subst):
    multiindex = tuple(_replace_indices_atomic(i, self, subst) for i in node.multiindex)
    child, = node.children

    if isinstance(child, ComponentTensor):
        # Indexing into ComponentTensor
        # Inline ComponentTensor and augment the substitution rules
        substitute = dict(subst)
        substitute.update(zip(child.multiindex, multiindex))
        return self(child.children[0], tuple(sorted(substitute.items())))
    else:
        # Replace indices
        child = self(child, subst)

        # Remove fixed indices
        if isinstance(child, (Constant, ListTensor)):
            if all(isinstance(i, Integral) for i in multiindex):
                # All indices fixed
                sub = child.array[multiindex]
                child = Literal(sub, dtype=child.dtype) if isinstance(child, Constant) else sub
                multiindex = ()

            elif any(isinstance(i, Integral) for i in multiindex):
                # Some indices fixed
                slices = tuple(i if isinstance(i, Integral) else slice(None) for i in multiindex)
                sub = child.array[slices]
                child = Literal(sub, dtype=child.dtype) if isinstance(child, Constant) else ListTensor(sub)
                multiindex = tuple(i for i in multiindex if not isinstance(i, Integral))

        if multiindex == node.multiindex and child == node.children[0]:
            return node
        else:
            return Indexed(child, multiindex)


@replace_indices.register(FlexiblyIndexed)
def replace_indices_flexiblyindexed(node, self, subst):
    dim2idxs = tuple(
        (
            offset if isinstance(offset, Integral) else _replace_indices_atomic(offset, self, subst),
            tuple((_replace_indices_atomic(i, self, subst), s if isinstance(s, Integral) else self(s, subst)) for i, s in idxs)
        )
        for offset, idxs in node.dim2idxs
    )

    child, = node.children
    assert not child.free_indices
    if dim2idxs == node.dim2idxs:
        return node
    else:
        return FlexiblyIndexed(child, dim2idxs)


@replace_indices.register(IndexSum)
def replace_indices_indexsum(node, self, subst):
    targets = set()
    for _, replacement in subst:
        if isinstance(replacement, Index):
            targets.add(replacement)
        elif isinstance(replacement, VariableIndex):
            targets.update(replacement.expression.free_indices)

    # Rename each summed index that a replacement brings in as a free index,
    # so that the sum does not capture it.
    renames = {i: Index(extent=i.extent) for i in node.multiindex if i in targets}
    indices = tuple(renames.get(i, i) for i in node.multiindex)
    child, = node.children
    summand = self(child, tuple(sorted((*subst, *renames.items()))))
    if not renames and summand == child:
        return node

    # The replacement can remove a summed index from the summand, for
    # example when it selects an entry of a ListTensor.  Each such index
    # multiplies the sum by its extent.
    active = tuple(i for i in indices if i in summand.free_indices)
    extent = prod(i.extent for i in indices if i not in summand.free_indices)
    return Product(Literal(extent, dtype=summand.dtype), IndexSum(summand, active))


def filtered_replace_indices(node, self, subst):
    """Wrapper for :func:`replace_indices`.  At each call removes
    substitution rules that do not apply."""
    if any(isinstance(k, VariableIndex) for k, _ in subst):
        raise NotImplementedError("Can not replace VariableIndex (will need inverse)")
    filtered_subst = tuple((k, v) for k, v in subst if k in node.free_indices)
    return replace_indices(node, self, filtered_subst)


@lru_cache(maxsize=None)
def _canonical_index(depth, extent):
    """The bound index at a binding depth in every canonical form."""
    return Index(extent=extent)


def canonical_bound_indices(expression):
    """Rename the bound indices of an expression by their binding depth.

    Expressions that differ only in the names of their bound indices have
    equal canonical forms, so the canonical form can identify an expression.
    All canonical forms share their bound indices, so they are not meant for
    code generation.

    :arg expression: a GEM expression
    :returns: the expression with canonically named bound indices
    """
    replacer = MemoizerArg(filtered_replace_indices)

    def canonicalise(node, self, depth):
        if isinstance(node, (ComponentTensor, IndexSum)):
            multiindex = tuple(_canonical_index(depth + position, index.extent)
                               for position, index in enumerate(node.multiindex))
            child, = node.children
            child = replacer(child, tuple(zip(node.multiindex, multiindex)))
            return type(node)(self(child, depth + len(multiindex)), multiindex)
        return reuse_if_untouched_arg(node, self, depth)

    return MemoizerArg(canonicalise)(expression, 0)


def remove_componenttensors(expressions, subst=()):
    """Removes all ComponentTensors in multi-root expression DAG."""
    mapper = MemoizerArg(filtered_replace_indices)
    return [mapper(expression, subst) for expression in expressions]


@singledispatch
def _constant_fold_zero(node, self):
    raise AssertionError("cannot handle type %s" % type(node))


_constant_fold_zero.register(Node)(reuse_if_untouched)


@_constant_fold_zero.register(Literal)
def _constant_fold_zero_literal(node, self):
    if not node.array.any():
        # A table of any shape that holds only zeros is a symbolic zero.
        return Zero(node.shape, dtype=node.dtype)
    else:
        return node


@_constant_fold_zero.register(ListTensor)
def _constant_fold_zero_listtensor(node, self):
    new_children = list(map(self, node.children))
    if all(isinstance(nc, Zero) for nc in new_children):
        return Zero(node.shape)
    elif new_children == node.children:
        return node
    else:
        return node.reconstruct(*new_children)


def constant_fold_zero(exprs):
    """Produce symbolic zeros from Literals

    :arg exprs: An iterable of gem expressions.
    :returns: A list of gem expressions where any Literal containing
        only zeros is replaced by symbolic Zero of the appropriate
        shape.

    We need a separate path for ListTensor so that its `reconstruct`
    method will not be called when the new children are `Zero()`s;
    otherwise Literal `0`s would be reintroduced.
    """
    mapper = Memoizer(_constant_fold_zero)
    return list(map(mapper, exprs))


def _selection_indices(multiindex, expressions):
    """Bound indices for a selection among expressions.

    Reusing the bound indices of one expression makes the selection
    deterministic, so that equal selections share their code.  Fresh indices
    replace them only where another expression has them free.

    :arg multiindex: bound indices of one of the expressions
    :arg expressions: the expressions to select from
    :returns: a multiindex with the same extents
    """
    if all(set(e.free_indices).isdisjoint(multiindex) for e in expressions):
        return multiindex
    return tuple(Index(extent=index.extent) for index in multiindex)


def factorise_list_tensors(expressions):
    r"""Factor out the common factors of the entries of each ListTensor.

    This rewrites :math:`[c x_0, \dots, c x_{n-1}]` as
    :math:`c [x_0, \dots, x_{n-1}]`.  Zero entries are ignored.

    For example, all derivatives of a basis function of a
    TensorFiniteElement contain the same Delta.  After the rewrite, this
    Delta is outside the ListTensor of derivatives, where IndexSum-Delta
    cancellation can eliminate it.

    Parameters
    ----------
    expressions : collections.abc.Iterable
        The roots of a multi-root GEM expression DAG.

    Returns
    -------
    list
        The roots of an equivalent DAG.
    """
    index_replacer = MemoizerArg(filtered_replace_indices)

    def factorise(node, self):
        node = reuse_if_untouched(node, self)
        if not isinstance(node, ListTensor):
            return node
        # Stop at each IndexSum to keep the sum factorisation of the entries.
        shape = node.array.flat[0].shape
        shape_indices = tuple(Index(extent=extent) for extent in shape)
        entries = [traverse_product(index_replacer(Indexed(child, shape_indices), ()),
                                    stop_at=lambda e: isinstance(e, IndexSum))[1]
                   for child in node.array.flat]
        nonzero = [factors for factors in entries if not any(isinstance(f, Zero) for f in factors)]
        if not nonzero:
            return node
        common = [f for f in dict.fromkeys(nonzero[0]) if all(f in factors for factors in nonzero[1:])]
        if not common:
            return node

        children = []
        for factors in entries:
            if factors in nonzero:
                factors = list(factors)
                for f in common:
                    factors.remove(f)
                children.append(ComponentTensor(Product(*factors), shape_indices))
            else:
                children.append(Zero(shape))
        indices = tuple(Index(extent=extent) for extent in node.array.shape) + shape_indices
        tensor = ListTensor(numpy.array(children).reshape(node.array.shape))
        return ComponentTensor(Product(*common, Indexed(tensor, indices)), indices)

    mapper = Memoizer(factorise)
    return list(map(mapper, expressions))


def _select_expression(expressions, index, cache):
    """Helper function to select an expression from a list of
    expressions with an index.  This function expect sanitised input,
    one should normally call :py:func:`select_expression` instead.

    :arg expressions: a tuple of expressions
    :arg index: an index (free, fixed or variable)
    :arg cache: a dict from the tuples of expressions already selected
        with this index to their selection, so that subexpressions shared
        within the DAGs are selected once
    :returns: an expression
    """
    try:
        return cache[expressions]
    except KeyError:
        return cache.setdefault(expressions, _select_expression_uncached(expressions, index, cache))


def _select_expression_uncached(expressions, index, cache):
    expr = expressions[0]
    if all(e == expr for e in expressions):
        return expr

    types = set(map(type, expressions))
    if types <= {Indexed, Zero}:
        multiindices = set(e.multiindex for e in expressions if isinstance(e, Indexed))
        if len(multiindices) > 1:
            # Each expression is indexed by a different multiindex.
            # Select the indexed expressions, not the tensors they index.
            return Indexed(ListTensor(expressions), (index,))
        multiindex, = multiindices
        # Shape only determined by free indices
        shape = tuple(i.extent for i in multiindex if isinstance(i, Index))

        def child(expression):
            if isinstance(expression, Indexed):
                return expression.children[0]
            elif isinstance(expression, Zero):
                return Zero(shape)
        return Indexed(_select_expression(tuple(map(child, expressions)), index, cache), multiindex)

    if types <= {Literal, Zero, Failure}:
        return partial_indexed(ListTensor(expressions), (index,))

    if types <= {ComponentTensor, Zero}:
        shape, = set(e.shape for e in expressions)
        multiindex = _selection_indices(
            next(e.multiindex for e in expressions
                 if isinstance(e, ComponentTensor)), expressions)
        children = remove_componenttensors([Indexed(e, multiindex) for e in expressions])
        return ComponentTensor(_select_expression(tuple(children), index, cache), multiindex)

    if types == {Delta}:
        if all(e.i == k and e.j == expr.j for k, e in enumerate(expressions)):
            return expr.reconstruct(index, expr.j)
        elif all(e.j == k and e.i == expr.i for k, e in enumerate(expressions)):
            return expr.reconstruct(expr.i, index)

    if types == {IndexSum}:
        extents = {tuple(i.extent for i in e.multiindex) for e in expressions}
        if len(extents) == 1:
            multiindex = _selection_indices(expr.multiindex, expressions)
            summands = [Indexed(ComponentTensor(e.children[0], e.multiindex),
                                multiindex)
                        for e in expressions]
            return IndexSum(_select_expression(tuple(summands), index, cache), multiindex)

    if len(types) == 1:
        cls, = types
        attributes = cls.__front__ + cls.__back__
        if (expr.children and all(
                len(e.children) == len(expr.children)
                and all(getattr(e, name) == getattr(expr, name)
                        for name in attributes)
                for e in expressions)):
            return expr.reconstruct(*(
                _select_expression(nth_children, index, cache)
                for nth_children in zip(*(e.children for e in expressions))))

    # Different facet expressions can always be selected as tensor entries.
    return partial_indexed(ListTensor(expressions), (index,))


def select_expression(expressions, index):
    """Select an expression from a list of expressions with an index.
    Semantically equivalent to

        partial_indexed(ListTensor(expressions), (index,))

    but has a much more optimised implementation.

    :arg expressions: a list of expressions of the same shape
    :arg index: an index (free, fixed or variable)
    :returns: an expression of the same shape as the given expressions
    """
    # Check arguments
    shape = expressions[0].shape
    assert all(e.shape == shape for e in expressions)

    # Sanitise input expressions
    first = expressions[0]
    if isinstance(first, ComponentTensor):
        alpha = _selection_indices(first.multiindex, expressions)
    else:
        alpha = tuple(Index() for s in shape)
    exprs = remove_componenttensors([Indexed(e, alpha) for e in expressions])

    # Factor the expressions recursively and convert result
    selected = _select_expression(tuple(exprs), index, {})
    return ComponentTensor(selected, alpha)


def replace_unit_vectors(sum_indices, factors):
    """Rewrite e_k[i] as Delta(i, k) for unit vectors e_k and summed indices i.

    :func:`delta_elimination` can then eliminate i.  Each i must be summed.
    If i were a free index of the result, its elimination would leave the
    entries of the result at i != k unwritten.  Keep indices that
    define or depend on a jagged bound in the original sum.

    :arg sum_indices: free indices for contractions
    :arg factors: product factors

    :returns: the factors, with each unit vector replaced
    """
    factors = list(factors)
    domain = set(sum_indices).union(*(factor.free_indices for factor in factors))
    parents = {parent for index in domain for parent in index.parents}
    for k, factor in enumerate(factors):
        if not isinstance(factor, Indexed) or len(factor.multiindex) != 1:
            continue
        index, = factor.multiindex
        table, = factor.children
        if (index in sum_indices and not index.parents and index not in parents
                and isinstance(table, Literal)):
            entries = numpy.flatnonzero(table.array)
            if len(entries) == 1 and table.array[entries[0]] == 1:
                factors[k] = Delta(index, int(entries[0]), dtype=factor.dtype)
    return factors


def delta_elimination(sum_indices, factors, index_replacer=None, indirect_only=False):
    """IndexSum-Delta cancellation.

    :arg sum_indices: free indices for contractions
    :arg factors: product factors
    :kwarg index_replacer: MemoizerArg(filtered_replace_indices)
    :kwarg indirect_only: only cancel a Delta that compares a
                          :class:`~.VariableIndex`, leaving one between two
                          plain indices to a later pass

    :returns: optimised (sum_indices, factors)
    """
    if index_replacer is None:
        index_replacer = MemoizerArg(filtered_replace_indices)

    sum_indices = list(sum_indices)  # copy for modification

    def substitute(expression, from_, to_):
        if from_ not in expression.free_indices:
            return expression
        elif isinstance(expression, Delta):
            return index_replacer(expression, ((from_, to_),))
        else:
            return Indexed(ComponentTensor(expression, (from_,)), (to_,))

    def cancellable(factors):
        return [(f, index)
                for f in factors if isinstance(f, Delta)
                if not indirect_only
                or isinstance(f.i, VariableIndex) or isinstance(f.j, VariableIndex)
                for index in (f.i, f.j)
                if index in sum_indices]

    delta_queue = cancellable(factors)
    while delta_queue:
        delta, from_ = delta_queue[0]
        to_, = list({delta.i, delta.j} - {from_})

        sum_indices.remove(from_)

        factors = [substitute(f, from_, to_) for f in factors]

        delta_queue = cancellable(factors)

    return sum_indices, factors


def associate(operator, operands):
    """Apply associativity rules to construct an operation-minimal expression tree.

    For best performance give factors that have different set of free indices.

    :arg operator: associative binary operator
    :arg operands: list of operands

    :returns: (reduced expression, # of floating-point operations)
    """
    if len(operands) > 32:
        # O(N^3) algorithm
        raise NotImplementedError("Not expected such a complicated expression!")

    def count(pair):
        """Operation count to reduce a pair of GEM expressions"""
        a, b = pair
        extents = [i.extent for i in set().union(a.free_indices, b.free_indices)]
        return numpy.prod(extents, dtype=int)

    flops = 0
    while len(operands) > 1:
        # Greedy algorithm: choose a pair of operands that are the
        # cheapest to reduce.
        a, b = min(combinations(operands, 2), key=count)
        flops += count((a, b))
        # Remove chosen factors, append their product
        operands.remove(a)
        operands.remove(b)
        operands.append(operator(a, b))
    result, = operands
    return result, flops


def _independent_contractions(sum_indices, groups):
    """Split a contraction into independent subproblems.

    Two contraction indices only interact if some factor carries both of
    them, so the factors and the indices form a graph whose connected
    components can be contracted separately.

    :arg sum_indices: free indices for contractions
    :arg groups: product factors, grouped by free indices
    :returns: a pair of the list of (indices, groups) subproblems and the
              list of groups carrying no contraction index
    """
    # Union-find over the contraction indices
    parent = {index: index for index in sum_indices}

    def find(index):
        if parent[index] == index:
            return index

        parent[index] = find(parent[index])
        return parent[index]

    index_set = set(sum_indices)
    shared = [[i for i in group.free_indices if i in index_set] for group in groups]
    for indices in shared:
        for index in indices[1:]:
            root, other = find(indices[0]), find(index)
            if root != other:
                parent[other] = root

    subproblems = OrderedDict((find(index), ([], [])) for index in sum_indices)
    for index in sum_indices:
        subproblems[find(index)][0].append(index)

    rest = []
    for group, indices in zip(groups, shared):
        if indices:
            subproblems[find(indices[0])][1].append(group)
        else:
            rest.append(group)
    return list(subproblems.values()), rest


def _contract(terms, sum_index):
    """Sum one index out of a list of product terms.

    :arg terms: list of product terms
    :arg sum_index: the index to contract
    :returns: (terms after the contraction, its flop count)
    """
    # Select terms that need to be part of the contraction
    contract = [t for t in terms if sum_index in t.free_indices]
    deferred = [t for t in terms if sum_index not in t.free_indices]

    # Optimise associativity
    # If no term depends on sum_index, the sum multiplies the terms by its extent.
    if contract:
        product, flops = associate(Product, contract)
        term = IndexSum(product, (sum_index,))
        flops += numpy.prod([i.extent for i in product.free_indices], dtype=int)
    else:
        term, flops = Literal(sum_index.extent), 0

    # Replace the contracted terms with the result of the contraction.
    return deferred + [term], flops


def _contract_in_order(sum_indices, groups):
    """Contract indices in the given order.

    :returns: (GEM expression, its flop count)
    """
    terms = groups[:]
    flops = 0
    for sum_index in sum_indices:
        terms, flops_ = _contract(terms, sum_index)
        flops += flops_

    # If some contraction indices were independent, then we may still
    # have several terms at this point.
    expression, flops_ = associate(Product, terms)
    return expression, flops + flops_


def _contract_greedily(sum_indices, groups):
    """Contract indices cheapest first.

    :returns: (GEM expression, its flop count)
    """
    remaining = list(sum_indices)
    ordering = []
    terms = groups[:]
    while remaining:
        sum_index = min(remaining, key=lambda index: _contract(terms, index)[1])
        remaining.remove(sum_index)
        ordering.append(sum_index)
        terms, _ = _contract(terms, sum_index)
    return _contract_in_order(ordering, groups)


# Bound the 3**factors product-tree search. Wider products use index
# orderings, with a greedy fallback when there are also many indices.
_MAX_PLANNED_FACTORS = 10


def _plan_contraction(sum_indices, groups):
    """Choose a product tree for one connected contraction.

    Every factor is a vertex and every contraction index joins the factors
    carrying it.  A product tree is built by dynamic programming over
    subsets of factors, and each index is reduced at the smallest subtree
    holding every factor that carries it, which is the earliest its
    reduction is legal.  Unlike a search over orderings of the indices,
    this can reduce an index over part of the product and multiply the
    rest in afterwards.

    :arg sum_indices: free indices for contractions, which must not split
                      into independent subproblems
    :arg groups: product factors, grouped by free indices
    :returns: optimised GEM expression and its arithmetic cost
    """
    # The plan only depends on which factors carry which indices, and on
    # their extents, so it is computed on the positions of the indices.
    indices = tuple(OrderedDict.fromkeys(chain(*(group.free_indices for group in groups))))
    position = {index: n for n, index in enumerate(indices)}
    tree, flops = _plan_product_tree(
        tuple(tuple(position[i] for i in group.free_indices) for group in groups),
        tuple(position[i] for i in sum_indices),
        tuple(index.extent for index in indices))

    def build(tree):
        node, reduced = tree
        expression = Product(*map(build, node)) if isinstance(node, tuple) else groups[node]
        return IndexSum(expression, tuple(indices[i] for i in reduced)) if reduced else expression

    return build(tree), flops


@lru_cache(maxsize=1024)
def _plan_product_tree(groups, sum_indices, extents):
    """Plan a product tree for factors carrying the given index positions.

    :arg groups: for each factor, the positions of its free indices
    :arg sum_indices: positions of the contraction indices
    :arg extents: extent of the index at each position
    :returns: the tree, as nested (factor or (left, right), reduced indices)
              pairs, and its arithmetic cost
    """
    # The factors each contraction index occurs in, as a bit mask
    incidence = {index: sum(1 << n for n, group in enumerate(groups) if index in group)
                 for index in sum_indices}

    full = (1 << len(groups)) - 1
    # Indices reducible once a subset of the factors has been multiplied
    reducible = {}
    for subset in range(1, full + 1):
        reducible[subset] = frozenset(index for index in sum_indices
                                      if not incidence[index] & ~subset)

    # Rank of each contraction index in the caller's ordering, to break ties.
    rank = {index: n for n, index in enumerate(sum_indices)}

    def size(free):
        return math.prod(extents[index] for index in free)

    def reduce_indices(free, indices):
        """Sum out indices, largest extent first, costing each reduction."""
        flops = 0
        indices = tuple(sorted(indices, key=lambda i: (-extents[i], rank[i])))
        for index in indices:
            flops += size(free)
            free = free - {index}
        return free, flops, indices

    # plans[subset] = (flops, factor or split, free indices, reduction indices)
    plans = {}
    for n, group in enumerate(groups):
        subset = 1 << n
        free, flops, indices = reduce_indices(frozenset(group), reducible[subset])
        plans[subset] = (flops, n, free, indices)

    for subset in range(1, full + 1):
        if subset in plans:
            continue
        best = None
        # Split the subset in two, taking each unordered split once
        lowest = subset & -subset
        part = (subset - 1) & subset
        while part:
            if part & lowest:
                other = subset ^ part
                left, right = plans[part], plans[other]
                free = left[2] | right[2]
                flops = left[0] + right[0] + size(free)
                indices = reducible[subset] - reducible[part] - reducible[other]
                free, extra, indices = reduce_indices(free, indices)
                candidate = (flops + extra, (part, other), free, indices)
                if best is None or candidate[0] < best[0]:
                    best = candidate
            part = (part - 1) & subset
        plans[subset] = best

    def tree(subset):
        _, node, _, indices = plans[subset]
        if isinstance(node, tuple):
            node = tuple(map(tree, node))
        return (node, indices)

    return tree(full), plans[full][0]


def _sum_factorise_connected(sum_indices, groups):
    """Sum factorise a single connected contraction.

    Plan small products as trees, retaining the supplied axis order on equal
    arithmetic. Wider products use an index-order search.

    :arg sum_indices: free indices for contractions, which must not split
                      into independent subproblems
    :arg groups: product factors, grouped by free indices
    :returns: optimised GEM expression
    """
    if not groups:
        return index_space_literal(sum_indices)

    if len(groups) <= _MAX_PLANNED_FACTORS:
        planned, planned_flops = _plan_contraction(sum_indices, groups)
        ordered, ordered_flops = _contract_in_order(sum_indices, groups)
        # Equal-work trees retain the supplied axes for streaming loops.
        return ordered if ordered_flops <= planned_flops else planned

    if len(sum_indices) > 6:
        expression, _ = _contract_greedily(sum_indices, groups)
        return expression

    # Prefer the index-order search on equal arithmetic. Its first ordering
    # follows the supplied axes and preserves streaming tensor-product loops.
    expression = None
    best_flops = numpy.inf
    for ordering in permutations(sum_indices):
        expr, flops = _contract_in_order(ordering, groups)
        if flops < best_flops:
            expression = expr
            best_flops = flops
    return expression


def sum_factorise(sum_indices, factors):
    """Optimise a tensor product through sum factorisation.

    :arg sum_indices: free indices for contractions
    :arg factors: product factors
    :returns: optimised GEM expression
    """
    if len(factors) == 0:
        return index_space_literal(sum_indices)

    # Form groups by free indices
    groups = groupby(factors, key=lambda f: f.free_indices)
    groups = [Product(*terms) for _, terms in groups]

    # Contractions that share no factor are independent of each other, so
    # factorise them separately rather than searching the orderings that
    # interleave them.
    subproblems, terms = _independent_contractions(sum_indices, groups)
    terms = terms + [_sum_factorise_connected(indices, subgroups)
                     for indices, subgroups in subproblems]
    if not terms:
        return one
    expression, _ = associate(Product, terms)
    return expression


def make_sum(summands):
    """Constructs an operation-minimal sum of GEM expressions."""
    groups = groupby(summands, key=lambda f: f.free_indices)
    summands = [Sum(*terms) for _, terms in groups]
    result, flops = associate(Sum, summands)
    return result


def make_product(factors, sum_indices=()):
    """Constructs an operation-minimal (tensor) product of GEM expressions."""
    return sum_factorise(sum_indices, factors)


def make_rename_map():
    """Creates an rename map for reusing the same index renames."""
    return defaultdict(Index)


def make_renamer(rename_map):
    r"""Creates a function for renaming indices when expanding products of
    IndexSums, i.e. applying to following rule:

        (\sum_i a_i)*(\sum_i b_i) ===> \sum_{i,i'} a_i*b_{i'}

    :arg rename_map: An rename map for renaming indices the same way
                     as functions returned by other calls of this
                     function.
    :returns: A function that takes an iterable of indices to rename,
              and returns (renamed indices, applier), where applier is
              a function that remap the free indices of GEM
              expressions from the old to the new indices.
    """
    def _renamer(rename_map, current_set, incoming):
        renamed = []
        renames = []
        for i in incoming:
            j = i
            while j in current_set:
                if isinstance(j, JaggedIndex) and j not in rename_map:
                    # The parents of a jagged index are renamed with it.
                    parents = tuple(rename_map[parent] for parent in j.parents)
                    rename_map[j] = JaggedIndex(extent=j.extent, parents=parents)
                j = rename_map[j]
            current_set.add(j)
            renamed.append(j)
            if i != j:
                renames.append((i, j))

        if renames:
            def applier(expr):
                pairs = [(i, j) for i, j in renames if i in expr.free_indices]
                if pairs:
                    current, renamed = zip(*pairs)
                    return Indexed(ComponentTensor(expr, current), renamed)
                else:
                    return expr
        else:
            applier = lambda expr: expr

        return tuple(renamed), applier
    return partial(_renamer, rename_map, set())


def _product_descent(expr):
    """The subexpressions a product-tree walk breaks into further factors.

    A contraction and a product are broken up, and so is the dividend of a
    division, but never its divisor.  This is the one rule shared by
    `traverse_product` and `repeated_contractions`.

    :arg expr: a GEM expression
    :returns: the subexpressions to descend into, empty when ``expr`` is
              itself a factor
    """
    if isinstance(expr, (IndexSum, Product)):
        return expr.children
    if isinstance(expr, Division):
        dividend, _ = expr.children
        # A reciprocal is a factor in its own right.
        return () if dividend == one else (dividend,)
    return ()


def traverse_product(expression, stop_at=None, renamer=None, index_replacer=None):
    """Traverses a product tree and collects factors, also descending into
    tensor contractions (IndexSum).  The numerators of divisions are
    also broken up, but not the denominators.

    :arg expression: a GEM expression
    :arg stop_at: Optional predicate on GEM expressions.  If specified
                  and returns true for some subexpression, that
                  subexpression is not broken into further factors
                  even if it is a product-like expression.
    :arg renamer: Optional renamer from :py:func:`make_renamer`.  Pass one
                  that has already seen the indices bound outside
                  ``expression``, so that the contracted indices hoisted
                  out of it stay distinct from those.
    :kwarg index_replacer: MemoizerArg(filtered_replace_indices)

    :returns: (sum_indices, terms)
              - sum_indices: list of indices to sum over
              - terms: list of product terms
    """
    if renamer is None:
        renamer = make_renamer(make_rename_map())
        # Reserve the free indices, so that the renamed sum indices differ from them.
        renamer(expression.free_indices)
    if index_replacer is None:
        index_replacer = MemoizerArg(filtered_replace_indices)

    sum_indices = []
    terms = []

    stack = [expression]
    while stack:
        expr = stack.pop()
        children = () if stop_at is not None and stop_at(expr) \
            else _product_descent(expr)
        if not children:
            terms.append(expr)
        elif isinstance(expr, IndexSum):
            indices, applier = renamer(expr.multiindex)
            sum_indices.extend(indices)
            stack.extend(index_replacer(applier(c), ()) for c in children)
        elif isinstance(expr, Division):
            # The divisor is not broken up, but becomes a factor of its own.
            stack.append(Division(one, expr.children[1]))
            stack.extend(children)
        else:
            stack.extend(reversed(children))

    return sum_indices, terms


def traverse_sum(expression, stop_at=None):
    """Traverses a summation tree and collects summands.

    :arg expression: a GEM expression
    :arg stop_at: Optional predicate on GEM expressions.  If specified
                  and returns true for some subexpression, that
                  subexpression is not broken into further summands
                  even if it is an addition.
    :returns: list of summand expressions
    """
    stack = [expression]
    result = []
    while stack:
        expr = stack.pop()
        if stop_at is not None and stop_at(expr):
            result.append(expr)
        elif isinstance(expr, Sum):
            stack.extend(reversed(expr.children))
        else:
            result.append(expr)
    return result


def _distributed_indexsum_term(term, indices):
    """Preserve a joint contraction domain after distributing one term."""
    active = tuple(index for index in indices if index in term.free_indices)
    missing = tuple(index for index in indices if index not in active)
    if not missing:
        return IndexSum(term, indices)

    domain = OrderedDict()

    def include(index):
        for parent in index.parents:
            include(parent)
        domain.setdefault(index)

    for index in indices:
        include(index)
    parents = {parent for index in domain for parent in index.parents}
    if all(not index.parents and index not in parents for index in missing):
        return IndexSum(Product(term, index_space_literal(missing)), active)

    retained = set(domain).difference(indices).union(active)
    for index in reversed(domain):
        if index in retained:
            retained.update(index.parents)
    retained = tuple(index for index in domain if index in retained)
    points = jagged_lattice(tuple(domain))
    if retained:
        positions = tuple(tuple(domain).index(index) for index in retained)
        multiplicity = numpy.zeros(tuple(index.extent for index in retained))
        numpy.add.at(multiplicity, tuple(points[:, p] for p in positions), 1)
        factor = Indexed(Literal(multiplicity), retained)
    else:
        factor = Literal(float(len(points)))
    active = tuple(index for index in retained if index in indices)
    return IndexSum(Product(term, factor), active)


def _separable_sum(node, indices):
    """Whether distributing a sum exposes smaller index dependencies."""
    if not isinstance(node, Sum):
        return False
    involved = indices.intersection(node.free_indices)
    return bool(involved) and any(
        any(indices.intersection(factor.free_indices) < involved
            for factor in traverse_product(summand)[1])
        for summand in traverse_sum(node))


def distribute_sum(expr, predicate):
    """Distribute selected sums through products and contractions.

    Memoisation is by object identity, which reuses each node of the DAG once.

    :arg expr: GEM expression to distribute
    :arg predicate: predicate selecting the operations to distribute
    :returns: the additive terms after distribution
    """
    results = {}
    active = {}
    stack = [(expr, False)]
    while stack:
        node, expanded = stack.pop()
        key = id(node)
        if key in results:
            continue
        if not expanded:
            stack.append((node, True))
            stack.extend((c, False) for c in node.children)
            continue
        active[key] = any(
            active[id(child)] for child in node.children) or predicate(node)
        if active[key] and isinstance(node, (Sum, IndexSum, Product)):
            if isinstance(node, Sum):
                results[key] = [
                    term
                    for child in node.children
                    for term in results[id(child)]]
            elif isinstance(node, IndexSum):
                body, = node.children
                results[key] = [
                    _distributed_indexsum_term(term, node.multiindex)
                    for term in results[id(body)]]
            else:  # Product
                a, b = node.children
                ta, tb = results[id(a)], results[id(b)]
                results[key] = [node] if len(ta) == 1 and len(tb) == 1 \
                    else [Product(x, y) for x in ta for y in tb]
        else:
            results[key] = [node]
    return results[id(expr)]


def is_linear_map(node, linear_indices):
    """Is a sum a linear map of exactly one form argument?

    :arg node: GEM expression
    :arg linear_indices: set of argument indices
    :returns: whether the sum depends on exactly one argument index
    """
    return (isinstance(node, (Sum, IndexSum))
            and len(linear_indices.intersection(node.free_indices)) == 1)


def has_linear_maps(expressions, linear_indices):
    """Does a GEM DAG contain sums representing argument linear maps?

    :arg expressions: roots of the GEM expression DAG
    :arg linear_indices: argument indices
    :returns: whether preserving linear maps can change the factorisation
    """
    linear_indices = frozenset(linear_indices)
    return any(is_linear_map(node, linear_indices)
               for node in traversal(tuple(expressions)))


def repeated_contractions(expression):
    """Find the contractions that occur more than once in a product tree.

    Flattening a contraction renames its indices apart, so a contraction
    used more than once becomes that many independent contractions and is
    evaluated once per use.  Keeping it whole preserves the sharing.

    :arg expression: a GEM expression
    :returns: the :class:`~.IndexSum` nodes occurring more than once as a
              factor of ``expression``
    """
    counts = Counter()
    stack = [expression]
    while stack:
        expr = stack.pop()
        # Only distinguish one use from several. Each node's children are
        # visited at most twice, even when shared products nest deeply.
        if counts[expr] == 2:
            continue
        counts[expr] += 1
        stack.extend(_product_descent(expr))
    return frozenset(expr for expr, count in counts.items()
                     if count > 1 and isinstance(expr, IndexSum))


def _indirect_delta_axes(node, self):
    """The axes compared by the indirect Deltas below a node, including its own.

    An indirect Delta compares a :class:`~.VariableIndex`, and is the only
    kind `cancel_indirect_deltas` cancels.  Memoising this over the DAG keeps
    the search for one linear, rather than re-walking the subtree at every
    enclosing contraction.

    :arg node: a GEM expression
    :arg self: memoizer visiting the DAG
    :returns: the indices some indirect Delta at or below ``node`` compares
    """
    axes = frozenset().union(*map(self, traversal_children(node)))
    if isinstance(node, Delta) and any(isinstance(i, VariableIndex)
                                       for i in (node.i, node.j)):
        axes = axes | {node.i, node.j}
    return axes


def _constant_map(index):
    """Find a constant lookup table and its indexing axes.

    :arg index: a plain or indirect index
    :returns: (array, multiindex) for an indirect lookup into a Literal,
              otherwise None
    """
    if not isinstance(index, VariableIndex):
        return None
    expression = index.expression
    if not isinstance(expression, Indexed):
        return None
    table, = expression.children
    if not isinstance(table, Literal):
        return None
    if not all(isinstance(i, Index) for i in expression.multiindex):
        return None
    return table.array, expression.multiindex


def pull_back_indirect_delta(sum_indices, factors, replacer):
    """Contract an indirect Delta's own axes before its column axis.

    ``sum_a (sum_rk v(r,k) delta(c(r,k), a)) T(a, q)`` is cancelled by
    `delta_elimination` substituting ``a := c(r,k)``, which makes ``T``
    depend on ``r`` and ``k`` and so forces that contraction inside the ``q``
    loop.  When ``r`` and ``k`` are contracted here and ``T`` carries indices
    of its own, summing them first can be cheaper: it yields a dense vector
    indexed by ``a``. Compare the gathered and dense contractions using the
    same arithmetic and storage model as linear-map preservation.

    :arg sum_indices: indices contracted over the product
    :arg factors: product factors
    :arg replacer: ``MemoizerArg(filtered_replace_indices)``
    :returns: new ``(sum_indices, factors)``, unchanged when no Delta is
              worth pulling back
    """
    for delta in factors:
        if not isinstance(delta, Delta):
            continue
        column = delta.j if isinstance(delta.i, VariableIndex) else delta.i
        variable = delta.i if isinstance(delta.i, VariableIndex) else delta.j
        if not isinstance(column, Index) or not isinstance(variable, VariableIndex):
            continue
        lookup = _constant_map(variable)
        if lookup is None:
            continue
        table, source_indices = lookup
        sources = frozenset(source_indices)
        if column not in sum_indices or not sources <= set(sum_indices):
            continue

        others = [f for f in factors if f is not delta]
        spanning = [f for f in others if column in f.free_indices]
        pulled = [f for f in others if column not in f.free_indices]
        if not spanning or not pulled:
            continue
        # A factor depending on a source axis must remain inside its sum.
        if any(sources.intersection(f.free_indices) for f in spanning):
            continue
        # Cancelling couples the spanning factors to the source indices.  That
        # only costs anything when they carry indices of their own.
        if not any(set(f.free_indices) - sources - {column} for f in spanning):
            continue

        vector = numpy.empty(column.extent, dtype=object)
        contributions = defaultdict(list)
        axes = tuple(dict.fromkeys(source_indices))
        for position in numpy.ndindex(*(i.extent for i in axes)):
            substitution = tuple(zip(axes, position))
            lookup_position = tuple(position[axes.index(i)] for i in source_indices)
            contributions[int(table[lookup_position])].append(substitution)
        for value in range(column.extent):
            terms = [make_product([replacer(f, substitution) for f in pulled])
                     for substitution in contributions.get(value, ())]
            # A reference basis function that no row maps onto contributes
            # nothing.
            vector[value] = make_sum(terms) if terms else Zero()

        rest = tuple(i for i in sum_indices if i not in sources)
        dense_factors = [Indexed(ListTensor(vector), (column,)), *spanning]
        # Compare the two ordinary contractions after cancelling the Delta.
        # Restrictions can make gathering cheaper than a dense pullback.
        gathered_indices, gathered_factors = delta_elimination(
            sum_indices, factors, index_replacer=replacer)
        gathered_factors = [replacer(f, ()) for f in gathered_factors]
        gathered = sum_factorise(gathered_indices, gathered_factors)
        dense = sum_factorise(rest, dense_factors)
        if estimate_cost((dense,)) < estimate_cost((gathered,)):
            return rest, dense_factors

    return sum_indices, factors


def cancel_indirect_deltas(expression):
    """Cancel indirect Deltas throughout a GEM expression DAG.

    `delta_elimination` only inspects top-level product factors, so a Delta
    inside a preserved linear map is invisible to it.  Flattening the product
    tree first exposes it, and hoists the contractions it sits under so that
    substituting the Delta's variable index cannot capture them.

    Only Deltas comparing a :class:`~.VariableIndex` are handled here.
    Cancelling them avoids materialising an identity tensor for an indirect
    lookup. Plain-index Deltas remain available to monomial collection.

    :arg expression: root of a scalar GEM expression
    :returns: the expression with those Deltas cancelled
    """
    replacer = MemoizerArg(filtered_replace_indices)
    expression = replacer(expression, ())
    delta_axes = Memoizer(_indirect_delta_axes)

    def visit(node, self):
        node = reuse_if_untouched(node, self)
        if not isinstance(node, IndexSum):
            return node
        if not delta_axes(node).intersection(node.multiindex):
            return node
        sum_indices, factors = traverse_product(node, index_replacer=replacer)
        cancelled, new_factors = pull_back_indirect_delta(
            sum_indices, factors, replacer)
        cancelled, new_factors = delta_elimination(
            cancelled, new_factors, index_replacer=replacer, indirect_only=True)
        if tuple(cancelled) == tuple(sum_indices) and tuple(new_factors) == tuple(factors):
            # Nothing cancelled, so rebuilding would only flatten the
            # contractions this node nests into a single product, and sum
            # factorisation needs them nested.
            return node
        factors = [replacer(factor, ()) for factor in new_factors]
        return IndexSum(make_product(factors), tuple(cancelled))

    return Memoizer(visit)(expression)


def _contract_listtensor(expression):
    """Collect geometry before tabulation in a contraction of tensor entries.

    Contracting a tensor assembled from local basis blocks can hide a common
    reference tabulation. Expand the contracted tensor axis and constant
    gathers, then collect equal point-dependent factors. The remaining
    coefficient expressions can be evaluated independently of the points.

    :arg expression: contraction with ComponentTensors removed
    :returns: a refactorised expression, or the input when no tensor is contracted
    """
    nodes = tuple(traversal((expression,)))
    bound = {i for node in nodes if isinstance(node, IndexSum) for i in node.multiindex}
    axes = {i for node in nodes if isinstance(node, Indexed)
            and isinstance(node.children[0], ListTensor)
            for i in node.multiindex if i in bound}
    if not axes:
        return expression
    for node in nodes:
        if isinstance(node, Indexed):
            for index in node.multiindex:
                lookup = _constant_map(index)
                if lookup is not None:
                    axes.update(i for i in lookup[1] if i in bound)
    expanded, = unroll_indexsum((expression,), predicate=lambda i: i in axes)
    # Import locally because refactorise uses the contraction primitives.
    from gem.refactorise import ATOMIC, COMPOUND, OTHER, FactorisationError, collect_monomials

    def classify(node):
        if not set(node.free_indices).intersection(expression.free_indices):
            return OTHER
        return ATOMIC if isinstance(node, (Indexed, FlexiblyIndexed)) else COMPOUND

    try:
        monomials, = collect_monomials((expanded,), classify)
    except FactorisationError:
        return expression
    return make_sum(sum_factorise(m.sum_indices, (*m.atomics, m.rest)) for m in monomials)


def contraction(expression):
    """Optimise the contractions of the tensor product at the root of
    the expression, including:

    - IndexSum-Delta cancellation
    - Sum factorisation

    This routine was designed with finite element coefficient
    evaluation in mind.
    """

    # Common memoizer to remove ComponentTensors
    index_replacer = MemoizerArg(filtered_replace_indices)

    # Eliminate annoying ComponentTensors
    expression = index_replacer(expression, ())

    def flatten(root):
        """Break the product tree at ``root`` up and cancel its Deltas."""
        # The contraction at the root is always broken up, as that is the
        # one being optimised
        keep = repeated_contractions(root)
        sum_indices, factors = traverse_product(
            root, index_replacer=index_replacer,
            stop_at=lambda e: e is not root and e in keep)
        sum_indices, factors = pull_back_indirect_delta(
            sum_indices, factors, index_replacer)
        factors = replace_unit_vectors(sum_indices, factors)
        sum_indices, factors = delta_elimination(
            sum_indices, factors, index_replacer=index_replacer)
        return sum_indices, [index_replacer(f, ()) for f in factors]

    # Flatten product tree, eliminate deltas, sum factorise
    def rebuild(expression):
        sum_indices, factors = flatten(expression)
        result = sum_factorise(sum_indices, factors)
        # A sum whose terms depend on fewer contracted indices hides the
        # factors of each term.  Distribute it and factorise each term.
        predicate = partial(_separable_sum, indices=frozenset(sum_indices))
        terms = distribute_sum(make_product(factors, sum_indices), predicate=predicate)
        if len(terms) > 1:
            distributed = make_sum([sum_factorise(*flatten(term)) for term in terms])
            if estimate_cost((distributed,)) < estimate_cost((result,)):
                result = distributed
        expanded = _contract_listtensor(expression)
        # Expanding tabulations trades loops for scalar expressions. Limit both
        # storage and expression growth when reducing the arithmetic.
        old_cost, new_cost = estimate_cost((result,)), estimate_cost((expanded,))
        if all(new <= old for new, old in zip(new_cost, old_cost)):
            return expanded
        return result

    # Sometimes the value shape is composed as a ListTensor, which
    # could get in the way of decomposing factors.  In particular,
    # this is the case for H(div) and H(curl) conforming tensor
    # product elements.  So if ListTensors are used, they are pulled
    # out to be outermost, so we can straightforwardly factorise each
    # of its entries.
    lt_fis = OrderedDict()  # ListTensor free indices
    for node in traversal((expression,)):
        if isinstance(node, Indexed):
            child, = node.children
            if isinstance(child, ListTensor):
                lt_fis.update(zip_longest(node.multiindex, ()))
    lt_fis = tuple(index for index in lt_fis if index in expression.free_indices)

    if lt_fis:
        # Rebuild each split component
        tensor = ComponentTensor(expression, lt_fis)
        entries = [Indexed(tensor, zeta) for zeta in numpy.ndindex(tensor.shape)]
        entries = [index_replacer(e, ()) for e in entries]
        return Indexed(ListTensor(
            numpy.array(list(map(rebuild, entries))).reshape(tensor.shape)
        ), lt_fis)
    else:
        # Rebuild whole expression at once
        return rebuild(expression)


@singledispatch
def _replace_delta(node, self):
    raise AssertionError("cannot handle type %s" % type(node))


_replace_delta.register(Node)(reuse_if_untouched)


@_replace_delta.register(Delta)
def _replace_delta_delta(node, self):
    i, j = node.i, node.j

    if isinstance(i, Index) or isinstance(j, Index):
        if isinstance(i, Index) and isinstance(j, Index):
            assert i.extent == j.extent
        if isinstance(i, Index):
            assert i.extent is not None
            size = i.extent
        if isinstance(j, Index):
            assert j.extent is not None
            size = j.extent
        return Indexed(Identity(size), (i, j))
    else:
        def expression(index):
            if isinstance(index, Integral):
                return Literal(index)
            elif isinstance(index, VariableIndex):
                return index.expression
            else:
                raise ValueError("Cannot convert running index to expression.")
        e_i = expression(i)
        e_j = expression(j)
        return Conditional(Comparison("==", e_i, e_j), one, Zero())


def replace_delta(expressions):
    """Lowers all Deltas in a multi-root expression DAG."""
    mapper = Memoizer(_replace_delta)
    return list(map(mapper, expressions))


@singledispatch
def _unroll_indexsum(node, self):
    """Unrolls IndexSums below a certain extent.

    :arg node: root of the expression
    :arg self: function for recursive calls
    """
    raise AssertionError("cannot handle type %s" % type(node))


_unroll_indexsum.register(Node)(reuse_if_untouched)


@_unroll_indexsum.register(IndexSum)  # noqa
def _(node, self):
    summand, = node.children
    # Unrolling a sum over the entries of an indirect Delta would split
    # the entries it selects into separate expressions.
    indirect = {index
                for delta in traversal((summand,)) if isinstance(delta, Delta)
                for i in (delta.i, delta.j) if isinstance(i, VariableIndex)
                for index in i.expression.free_indices}
    unroll = tuple(index for index in node.multiindex
                   if self.predicate(index) and index not in indirect)
    if unroll:
        # Unrolling
        summand = self(node.children[0])
        shape = tuple(index.extent for index in unroll)
        tensor = ComponentTensor(summand, unroll)
        unrolled = Sum(*(Indexed(tensor, alpha) for alpha in numpy.ndindex(shape)))
        return IndexSum(unrolled, tuple(index for index in node.multiindex
                                        if index not in unroll))
    else:
        return reuse_if_untouched(node, self)


def unroll_indexsum(expressions, predicate):
    """Unrolls IndexSums below a specified extent.

    :arg expressions: list of expression DAGs
    :arg predicate: a predicate function on :py:class:`Index` objects
                    that tells whether to unroll a particular index
    :returns: list of expression DAGs with some unrolled IndexSums
    """
    mapper = Memoizer(_unroll_indexsum)
    mapper.predicate = predicate
    return list(map(mapper, expressions))


def aggressive_unroll(expression):
    """Aggressively unrolls all loop structures."""
    # Unroll expression shape
    if expression.shape:
        tensor = numpy.empty(expression.shape, dtype=object)
        for alpha in numpy.ndindex(expression.shape):
            tensor[alpha] = Indexed(expression, alpha)
        expression, = remove_componenttensors((ListTensor(tensor),))

    # Unroll summation
    expression, = unroll_indexsum((expression,), predicate=lambda index: True)
    expression, = remove_componenttensors((expression,))
    return expression


def factorise_scalar_sums(expression):
    """Factor common products from scalar sums when this lowers GEM cost.

    Scalar geometry and basis-transformation expressions are simplified below
    the indexed contraction structure.  Contractions are indivisible factors:
    their bound indices cannot move through an enclosing sum.  Sums carrying
    free indices are left to the contraction planner, whose cost model
    includes their iteration domains.

    :arg expression: root of a GEM expression
    :returns: the expression with profitable common product factors extracted
    """
    def choose(node):
        if node.free_indices:
            return node
        summands = traverse_sum(node)
        if len(summands) < 2:
            return node

        factorisations = []
        for summand in summands:
            _, factors = traverse_product(
                summand,
                stop_at=lambda factor: isinstance(factor, IndexSum),
            )
            factorisations.append(factors)

        common = Counter(factorisations[0])
        for factors in factorisations[1:]:
            common &= Counter(factors)
        if not common:
            return node

        common_factors = list(common.elements())
        remainders = []
        for factors in factorisations:
            remaining_common = common.copy()
            remaining = []
            for factor in factors:
                if remaining_common[factor]:
                    remaining_common[factor] -= 1
                else:
                    remaining.append(factor)
            remainders.append(make_product(remaining))

        candidate = make_product(
            (*common_factors, make_sum(remainders)))
        if candidate.free_indices != node.free_indices:
            return node
        if estimate_cost((candidate,)) < estimate_cost((node,)):
            return candidate
        return node

    def visit(node, self):
        node = reuse_if_untouched(node, self)
        if isinstance(node, Sum):
            node = choose(node)
        return node

    return Memoizer(visit)(expression)


def _indirect_gathers(expression):
    """Find the maps that an expression reads tabulations through.

    :arg expression: the root of a scalar GEM expression
    :returns: an ordered mapping from each :class:`~.VariableIndex` that
              indexes a tabulation to the number of rows it selects from
    """
    gathers = OrderedDict()
    for node in traversal((expression,)):
        if isinstance(node, Indexed):
            aggregate, = node.children
            for index, extent in zip(node.multiindex, aggregate.shape):
                if isinstance(index, VariableIndex) and index.expression.free_indices:
                    gathers.setdefault(index, extent)
    return gathers


def tabulate_indirect_contractions(expression):
    """Evaluate a contraction one time for each row of its tabulation.

    An expression can read a tabulation through a map.  Each argument of the map
    selects one row, and two arguments can select the same row.  A
    contraction that reads the tabulation through the map thus repeats work.

    This function evaluates the contraction for each row, then reads those
    results through the map.  The rewrite is correct only if the map does not
    change with the contracted indices, and no other part of the contraction
    uses the argument.  It is faster only when the gathers that share a
    tabulation have more arguments between them than the tabulation has rows.

    :arg expression: the root of a scalar GEM expression
    :returns: the expression with each such contraction evaluated one time
              for each row
    """
    gathers = _indirect_gathers(expression)
    if not gathers:
        return expression

    row_indices = {}
    candidates = OrderedDict()

    def rename(node, self, substitution):
        target, replacement = substitution
        if isinstance(node, Indexed):
            aggregate, = node.children
            multiindex = tuple(replacement if index == target else index
                               for index in node.multiindex)
            return Indexed(self(aggregate, substitution), multiindex)
        return reuse_if_untouched_arg(node, self, substitution)

    for node in traversal((expression,)):
        if not isinstance(node, IndexSum):
            continue
        body, = node.children
        free = frozenset(body.free_indices)
        contracted = frozenset(node.multiindex)
        for gather, nrows in gathers.items():
            arguments = frozenset(gather.expression.free_indices)
            if not (arguments <= free and arguments.isdisjoint(contracted)):
                continue
            row = row_indices.setdefault(nrows, Index(extent=nrows))
            per_row = MemoizerArg(rename)(body, (gather, row))
            if arguments.isdisjoint(per_row.free_indices):
                tabulation = ComponentTensor(IndexSum(per_row, node.multiindex), (row,))
                candidates.setdefault(tabulation, {})[node] = Indexed(tabulation, (gather,))

    for replacements in candidates.values():
        def replace(node, self):
            if node in replacements:
                return replacements[node]
            return reuse_if_untouched(node, self)

        candidate = Memoizer(replace)(expression)
        if estimate_cost((candidate,)) < estimate_cost((expression,)):
            expression = candidate
    return expression
