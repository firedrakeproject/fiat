import inspect
from abc import ABCMeta, abstractmethod, abstractproperty
from collections.abc import Hashable
from functools import cache
from itertools import chain

import gem
import numpy
from gem.interpreter import evaluate
from gem.utils import cached_property

from finat.quadrature import make_quadrature


def broadcast_tensor(expression, multiindex):
    """Reshape a tensor expression, broadcasting over the indices it lacks.

    :arg expression: an indexed tensor.
    :arg multiindex: the indices to turn into a shape.
    :returns: ``expression`` as a tensor of the extents of ``multiindex``.

    :class:`gem.ComponentTensor` requires every index to be free in the
    expression, which a cellwise constant, say, does not satisfy.  Multiply
    by ones to broadcast over the missing indices.
    """
    missing = tuple(i for i in multiindex if i not in expression.free_indices)
    if missing:
        ones = gem.Literal(numpy.ones(tuple(i.extent for i in missing)))
        expression = gem.Product(expression, gem.Indexed(ones, missing))
    return gem.ComponentTensor(expression, multiindex)


@cache
def _init_signature(cls):
    """Return the signature of the ``__init__`` method of cls."""
    return inspect.signature(cls.__init__)


def _freeze(value):
    """Return an immutable and hashable copy of value."""
    if isinstance(value, (list, tuple)):
        return tuple(map(_freeze, value))
    elif isinstance(value, dict):
        return frozenset((k, _freeze(v)) for k, v in value.items())
    elif isinstance(value, numpy.ndarray):
        return (numpy.ndarray, value.dtype.str, value.shape, value.tobytes())
    else:
        assert isinstance(value, Hashable)
        return value


class FiniteElementBase(metaclass=ABCMeta):
    """Abstract base class for FInAT finite elements."""

    def __new__(cls, *args, **kwargs):
        self = super().__new__(cls)
        self._init_args = (args, kwargs)
        return self

    def __getnewargs_ex__(self):
        return self._init_args

    @cached_property
    def _hash_key(self):
        """The hash key of this element, which holds its type and its constructor arguments."""
        args, kwargs = self._init_args
        bound = _init_signature(type(self)).bind(self, *args, **kwargs)
        bound.apply_defaults()
        arguments = tuple(bound.arguments.items())[1:]
        return (type(self), _freeze(arguments))

    def __hash__(self):
        return hash(self._hash_key)

    def __eq__(self, other):
        """Return whether self and other are the same element.

        Two elements compare equal when they have the same type and were
        constructed with the same arguments. The arguments are matched to the
        parameters of ``__init__`` before the comparison, so
        ``Lagrange(cell, 2)`` and ``Lagrange(cell, degree=2)`` are equal, and
        so are ``Hermite(cell)`` and ``Hermite(cell, degree=3)``.
        """
        return type(self) is type(other) and self._hash_key == other._hash_key

    @property
    def needs_coordinate_mapping(self):
        """Whether element evaluation requires a coordinate mapping."""
        return False

    @abstractproperty
    def cell(self):
        '''The reference cell on which the element is defined.'''

    @property
    def complex(self):
        '''The reference cell complex over which bases are defined.
           Can be different than self.cell in the case of macro elements.'''

    @abstractproperty
    def degree(self):
        '''The degree of the embedding polynomial space.

        In the tensor case this is a tuple.
        '''

    @abstractproperty
    def formdegree(self):
        '''Degree of the associated form (FEEC)'''

    @abstractmethod
    def entity_dofs(self):
        '''Return the map of topological entities to degrees of
        freedom for the finite element.'''

    @property
    def entity_permutations(self):
        '''Returns a nested dictionary that gives, for each dimension,
        for each entity, and for each possible entity orientation, the
        DoF permutation array that maps the entity local DoF ordering
        to the canonical global DoF ordering.

        The entity permutations `dict` for the degree 4 Lagrange finite
        element on the interval, for instance, is given by:

        .. code-block:: python3

            {0: {0: {0: [0]},
                 1: {0: [0]}},
             1: {0: {0: [0, 1, 2],
                     1: [2, 1, 0]}}}

        Note that there are two entities on dimension ``0`` (vertices),
        each of which has only one possible orientation, while there is
        a single entity on dimension ``1`` (interval), which has two
        possible orientations representing non-reflected and reflected
        intervals.
        '''
        raise NotImplementedError(f"entity_permutations not yet implemented for {type(self)}")

    @cached_property
    def _entity_closure_dofs(self):
        # Compute the nodes on the closure of each sub_entity.
        entity_dofs = self.entity_dofs()
        return {dim: {e: sorted(chain(*[entity_dofs[d][se]
                                        for d, se in sub_entities]))
                      for e, sub_entities in entities.items()}
                for dim, entities in self.cell.sub_entities.items()}

    def entity_closure_dofs(self):
        '''Return the map of topological entities to degrees of
        freedom on the closure of those entities for the finite
        element.'''
        return self._entity_closure_dofs

    def is_dg(self):
        '''Return whether this element is fully discontinuous.'''
        edofs = self.entity_dofs()
        to_int = lambda x: sum(x) if isinstance(x, tuple) else x
        sd = to_int(max(edofs))
        for dim in edofs:
            if to_int(dim) == sd:
                continue
            if any(len(edofs[dim][e]) > 0 for e in edofs[dim]):
                return False
        return True

    @cached_property
    def _entity_support_dofs(self):
        esd = {}
        for entity_dim in self.cell.sub_entities.keys():
            beta = self.get_indices()
            zeta = self.get_value_indices()

            entity_cell = self.cell.construct_subelement(entity_dim)
            quad = make_quadrature(entity_cell, (2*numpy.array(self.degree)).tolist())

            eps = 1.e-8  # Is this a safe value?

            result = {}
            for f in self.entity_dofs()[entity_dim].keys():
                # Tabulate basis functions on the facet
                vals, = self.basis_evaluation(0, quad.point_set, entity=(entity_dim, f)).values()
                # Integrate the square of the basis functions on the facet.
                ints = gem.IndexSum(
                    gem.Product(gem.IndexSum(gem.Product(gem.Indexed(vals, beta + zeta),
                                                         gem.Indexed(vals, beta + zeta)), zeta),
                                quad.weight_expression),
                    quad.point_set.indices
                )
                evaluation, = evaluate([gem.ComponentTensor(ints, beta)])
                ints = evaluation.arr.flatten()
                assert evaluation.fids == ()
                result[f] = [dof for dof, i in enumerate(ints) if i > eps]

            esd[entity_dim] = result
        return esd

    def entity_support_dofs(self):
        '''Return the map of topological entities to degrees of
        freedom that have non-zero support on those entities for the
        finite element.'''
        return self._entity_support_dofs

    @abstractmethod
    def space_dimension(self):
        '''Return the dimension of the finite element space.'''

    @abstractproperty
    def index_shape(self):
        '''A tuple indicating the number of degrees of freedom in the
        element. For example a scalar quadratic Lagrange element on a triangle
        would return (6,) while a vector valued version of the same element
        would return (6, 2)'''

    @abstractproperty
    def value_shape(self):
        '''A tuple indicating the shape of the element.'''

    @property
    def fiat_equivalent(self):
        '''The FIAT element equivalent to this FInAT element.'''
        raise NotImplementedError(
            f"Cannot make equivalent FIAT element for {type(self).__name__}"
        )

    def get_indices(self):
        '''A tuple of GEM :class:`Index` of the correct extents to loop over
        the basis functions of this element.'''

        return tuple(gem.Index(extent=d) for d in self.index_shape)

    def get_value_indices(self):
        '''A tuple of GEM :class:`~gem.Index` of the correct extents to loop over
        the value shape of this element.'''

        return tuple(gem.Index(extent=d) for d in self.value_shape)

    @abstractmethod
    def basis_evaluation(self, order, ps, entity=None, coordinate_mapping=None):
        '''Return code for evaluating the element at known points on the
        reference element.

        :param order: return derivatives up to this order.
        :param ps: the point set object.
        :param entity: the cell entity on which to tabulate.
        :param coordinate_mapping: a
           :class:`~.physically_mapped.PhysicalGeometry` object that
           provides physical geometry callbacks (may be None).
        '''

    def _stack_tabulations(self, order, ps, entity=None, coordinate_mapping=None):
        """Tabulate on each point set of a union, stacking on the point index.

        :arg order: return derivatives up to this order.
        :arg ps: the :class:`~finat.point_set.UnionPointSet` to tabulate on.
        :arg entity: the cell entity on which to tabulate.
        :arg coordinate_mapping: a :class:`~.physically_mapped.PhysicalGeometry`
            object that provides physical geometry callbacks (may be None).
        :returns: the tabulation on the whole of ``ps``, as
            :meth:`basis_evaluation` returns.

        A union of points has no structure of its own, so structured elements
        tabulate on each point set in turn and stack the tabulations here.
        """
        tables = [self.basis_evaluation(order, sub, entity,
                                        coordinate_mapping=coordinate_mapping)
                  for sub in ps.point_sets]
        keys, = set(map(frozenset, tables))
        p, = ps.indices
        multiindex = tuple(chain(self.get_indices(), self.get_value_indices()))

        def concatenate(alpha):
            # The point indices of each table are free indices.
            # Promote them to a shape that Concatenate can join.
            pieces = [broadcast_tensor(gem.Indexed(table[alpha], multiindex),
                                       sub.indices)
                      for table, sub in zip(tables, ps.point_sets)]
            return gem.ComponentTensor(
                gem.Indexed(gem.Concatenate(*pieces), (p,)), multiindex)

        return {alpha: concatenate(alpha) for alpha in keys}

    @abstractmethod
    def point_evaluation(self, order, refcoords, entity=None, coordinate_mapping=None):
        '''Return code for evaluating the element at an arbitrary points on
        the reference element.

        :param order: return derivatives up to this order.
        :param refcoords: GEM expression representing the coordinates
                          on the reference entity.  Its shape must be
                          a vector with the correct dimension, its
                          free indices are arbitrary.
        :param entity: the cell entity on which to tabulate.
        :param coordinate_mapping: a
           :class:`~.physically_mapped.PhysicalGeometry` object that
           provides physical geometry callbacks (may be None).
        '''

    @property
    def dual_basis(self):
        '''Return a dual evaluation gem weight tensor Q and point set x to dual
        evaluate a function fn at.

        The general dual evaluation is then Q * fn(x) (the contraction of Q
        with fn(x) along the the indices of x and any shape introduced by fn).

        If the dual weights are scalar then Q, for a general scalar FIAT
        element, is a matrix with dimensions

        .. code-block:: text

            (num_nodes, num_points)

        If the dual weights are tensor valued then Q, for a general tensor
        valued FIAT element, is a tensor with dimensions

        .. code-block:: text

            (num_nodes, num_points, dual_weight_shape[0], ..., dual_weight_shape[n])

        If the dual basis is of a tensor product or FlattenedDimensions element
        with N factors then Q in general is a tensor with dimensions

        .. code-block:: text

            (num_nodes_factor1, ..., num_nodes_factorN,
             num_points_factor1, ..., num_points_factorN,
             dual_weight_shape[0], ..., dual_weight_shape[n])

        where num_points_factorX are made free indices that match the free
        indices of x (which is now a TensorPointSet).

        If the dual basis is of a tensor finite element with some shape
        (S1, S2, ..., Sn) then the tensor element tQ is constructed from the
        base element's Q by taking the outer product with appropriately sized
        identity matrices:

        .. code-block:: text

            tQ = Q ⊗ 𝟙ₛ₁ ⊗ 𝟙ₛ₂ ⊗ ... ⊗ 𝟙ₛₙ

        .. note::

            When Q is returned, the contraction indices of the point set are
            already free indices rather than being left in its shape (as either
            ``num_points`` or ``num_points_factorX``). This is to avoid index
            labelling confusion when performing the dual evaluation
            contraction.

        .. note::

            FIAT element dual bases are built from their ``Functional.pt_dict``
            properties. Therefore any FIAT dual bases with derivative nodes
            represented via a ``Functional.deriv_dict`` property does not
            currently have a FInAT dual basis.
        '''
        raise NotImplementedError(
            f"Dual basis not defined for element {type(self).__name__}"
        )

    @cached_property
    def summands(self):
        """Return the leaves of the direct-sum decomposition.

        For ``E = E_1 ⊕ ... ⊕ E_n``, return ``(E_1, ..., E_n)``.  For an
        element that is not a direct sum, return ``(E,)``.  The summands are
        in basis order.

        Returns
        -------
        tuple
            The direct-sum leaves on this element's cell.
        """
        from finat.enriched import as_enriched  # Avoid circular import
        enriched = as_enriched(self)
        if enriched is None:
            return (self,)
        return enriched.summands

    def dual_evaluation(self, fn, coordinate_mapping=None):
        '''Get a GEM expression for performing the dual basis evaluation at
        the nodes of the reference element. Currently only works for flat
        elements: tensor elements are implemented in
        :class:`TensorFiniteElement`.

        :param fn: Callable representing the function to dual evaluate.
                   Callable should take in an :class:`AbstractPointSet` and
                   return a GEM expression for evaluation of the function at
                   those points.
        :param coordinate_mapping: a
           :class:`~.physically_mapped.PhysicalGeometry` object that
           provides physical geometry callbacks (may be None).
        :returns: A tuple ``(evaluation, point_indices, basis_indices)`` where
                  ``evaluation`` is summed over the value shape but still has
                  ``point_indices`` free, leaving the caller to choose how to
                  contract over the points. The given ``basis_indices`` are
                  those needed to form a return expression for the code which
                  is compiled from ``evaluation`` (alongside any argument
                  multiindices already encoded within ``fn``)
        '''
        # Only a direct sum can dual evaluate each summand on its own points,
        # so bring the sum outermost first.
        from finat.enriched import as_enriched  # Avoid circular import
        summands = as_enriched(self)
        if summands is not None and summands is not self:
            return summands.dual_evaluation(fn, coordinate_mapping=coordinate_mapping)
        return self._dual_evaluation(fn, coordinate_mapping=coordinate_mapping)

    def _dual_evaluation(self, fn, coordinate_mapping=None):
        """Dual evaluate an element that is not a direct sum.

        :arg fn: Callable representing the function to dual evaluate.
            Callable should take in an :class:`AbstractPointSet` and return a
            GEM expression for evaluation of the function at those points.
        :arg coordinate_mapping: a :class:`~.physically_mapped.PhysicalGeometry`
            object that provides physical geometry callbacks (may be None).
        :returns: an ``(evaluation, point_indices, basis_indices)`` triple, as
            :meth:`dual_evaluation` returns.

        :meth:`dual_evaluation` rewrites an element as a direct sum before
        calling this, so the element here has a single set of points.
        """
        Q, x = self.dual_basis
        Q = self.dual_transformation(Q, coordinate_mapping=coordinate_mapping)

        expr = fn(x)
        # NOTE: any shape indices in the expression are because the
        # expression is tensor valued.
        assert expr.shape == Q.shape[len(Q.shape)-len(expr.shape):]
        shape_indices = gem.indices(len(expr.shape))
        basis_indices = gem.indices(len(Q.shape) - len(expr.shape))
        Qi = Q[basis_indices + shape_indices]
        expri = expr[shape_indices]
        evaluation = gem.IndexSum(Qi * expri, shape_indices)
        return evaluation, x.indices, basis_indices

    def dual_transformation(self, Q, coordinate_mapping=None):
        """Transforms reference dual evaluation into physical dual evaluation.

        :param Q: The reference dual evaluation gem weight tensor
            mapping quadrature points to reference degrees of freedom.
        :param coordinate_mapping: a
           :class:`~.physically_mapped.PhysicalGeometry` object that
           provides physical geometry callbacks (may be None).
        :returns: The physical dual evaluation gem weight tensor.
        """
        return Q

    @abstractproperty
    def mapping(self):
        '''Appropriate mapping from the reference cell to a physical cell for
        all basis functions of the finite element.'''

    @cached_property
    def has_pointwise_dual_basis(self):
        '''Whether this element's dual basis consists only of point
        evaluation functionals.'''
        try:
            Q, ps = self.dual_basis
        except NotImplementedError:
            return False
        # Check whether the weight matrix is a product of identity matrices
        # A pointwise dual basis has gem.Delta as the only terminal node
        children = [Q]
        while children:
            nodes = []
            for c in children:
                if isinstance(c, gem.Delta):
                    pass
                elif isinstance(c, gem.gem.Terminal):
                    return False
                else:
                    nodes.extend(c.children)
            children = nodes
        return True


def entity_support_dofs(elem, entity_dim):
    '''Return the map of entity id to the degrees of freedom for which
    the corresponding basis functions take non-zero values.

    :arg elem: FInAT finite element
    :arg entity_dim: Dimension of the cell subentity.
    '''
    return elem.entity_support_dofs()[entity_dim]
