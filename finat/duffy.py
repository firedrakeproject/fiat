"""Sum-factorised tabulation of simplicial elements on collapsed point sets."""

from functools import cached_property

import numpy
import scipy.sparse

import gem
from gem.gem import one
from gem.jagged import simplex_lattice_ranks
from gem.optimise import remove_componenttensors

from FIAT.expansions import DuffyExpansionSet
from FIAT.reference_element import ufc_simplex
from finat.physically_mapped import MappedTabulation
from finat.point_set import CollapsedTensorProductPointSet, PointSet, PointSingleton


class LatticeTabulation(MappedTabulation):
    r"""A flattened public tabulation with a known lattice basis.

    Parameters
    ----------
    matrix : scipy.sparse.csr_array
        The basis map :math:`C` in :math:`\phi = C b`, with rows in public
        degree-of-freedom order and columns in lattice order.
    lattice : tuple of gem.Index
        The axes of the lattice in flattening order.
    tables : dict
        Scalar expressions with the lattice and point indices free, indexed
        by derivative multi-index.
    """

    def __init__(self, matrix: scipy.sparse.csr_array, lattice: tuple[gem.Index, ...],
                 tables: dict[tuple[int, ...], gem.Node]) -> None:
        flattened = {alpha: gem.Zero((matrix.shape[1],)) if isinstance(table, gem.Zero)
                     else gem.FlattenedTensor(table, lattice) for alpha, table in tables.items()}
        super().__init__(basis_transformation(matrix), flattened)
        self.matrix = matrix
        self.lattice = lattice
        self._tables = tables

    def lattice_values(self, order: int, lattice: tuple[gem.Index, ...]) -> dict[tuple[int, ...], gem.Node]:
        """Bind the scalar expressions for derivatives of one order.

        Parameters
        ----------
        order : int
            Total derivative order.
        lattice : tuple of gem.Index
            Indices in the same order as the tabulated lattice axes.

        Returns
        -------
        dict
            Scalar expressions with the lattice and point indices free,
            indexed by derivative multi-index.
        """
        tables = {alpha: table for alpha, table in self._tables.items() if sum(alpha) == order}
        substitution = tuple(zip(self.lattice, lattice))
        return dict(zip(tables, remove_componenttensors(tables.values(), substitution)))

    @cached_property
    def _columns(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        return _sparse_rows(self.matrix.T.tocsr())

    def lattice_dofs(self, lattice: tuple[gem.Index, ...]) -> tuple[gem.VariableIndex, gem.Node, tuple[gem.Index, ...]]:
        r"""Bind the public degrees of freedom associated with each lattice point.

        Parameters
        ----------
        lattice : tuple of gem.Index
            Indices in the same order as the tabulated lattice axes.

        Returns
        -------
        tuple
            A public degree-of-freedom index, its coefficient in the lattice
            column of the basis transformation, and any index enumerating the
            entries in that column.
        """
        dofs, weights = self._columns
        ranks = simplex_lattice_ranks(lattice)
        if dofs.shape[1] == 1 and numpy.all(weights == 1):
            index = gem.Indexed(gem.Literal(dofs[ranks, 0], dtype=gem.uint_type), lattice)
            return gem.VariableIndex(index), one, ()

        rank = gem.VariableIndex(gem.Indexed(gem.Literal(ranks, dtype=gem.uint_type), lattice))
        entry = gem.Index(extent=dofs.shape[1])
        index = gem.Indexed(gem.Literal(dofs, dtype=gem.uint_type), (rank, entry))
        weight = gem.Indexed(gem.Literal(weights), (rank, entry))
        return gem.VariableIndex(index), weight, (entry,)


class DuffyElement:
    r"""Mixin for scalar elements whose expansion set factors on collapsed coordinates.

    On a :class:`~.CollapsedTensorProductPointSet`, the element tabulates the
    lattice functions :math:`b` of its :class:`~FIAT.expansions.DuffyExpansionSet`
    as sums of products of one-dimensional tables, and maps them to its basis
    :math:`\phi = C b` with a sparse matrix :math:`C`.
    """

    def basis_evaluation(self, order, ps, entity=None, coordinate_mapping=None):
        """Return code for evaluating the element at known points on the
        reference element.

        On a collapsed point set on the UFC simplex, the values and first
        derivatives on the cell are sum-factorised.  Collapsed point sets
        with points only known at runtime are evaluated at their
        coordinates.  Any other request is an ordinary evaluation.
        """
        if isinstance(ps, CollapsedTensorProductPointSet):
            if not all(isinstance(factor, (PointSet, PointSingleton))
                       and factor.points.dtype != object for factor in ps.factors):
                return self.point_evaluation(order, ps.expression, entity=entity,
                                             coordinate_mapping=coordinate_mapping)
            sd = self.cell.get_spatial_dimension()
            if (order <= 1 and entity in {None, (self.cell.get_dimension(), 0)}
                    and isinstance(self._element.get_nodal_basis().get_expansion_set(), DuffyExpansionSet)
                    and not self.complex.is_macrocell()
                    and numpy.allclose(self.cell.get_vertices(), ufc_simplex(sd).get_vertices())):
                return self.duffy_evaluation(order, ps)
        return super().basis_evaluation(order, ps, entity=entity,
                                        coordinate_mapping=coordinate_mapping)

    def duffy_evaluation(self, order, ps):
        """Return the sum-factorised tabulation on a collapsed point set.

        Parameters
        ----------
        order : int
            0 for the values, 1 for the values and first derivatives.
        ps : CollapsedTensorProductPointSet
            The points on the UFC simplex, with numerical factors.

        Returns
        -------
        LatticeTabulation
            A map from derivative multi-index to the public basis functions,
            with access to the lattice functions and basis transformation.
        """
        poly_set = self._element.get_nodal_basis()
        expansion_set = poly_set.get_expansion_set()
        n = poly_set.get_embedded_degree()
        eta = tuple(factor.points.reshape(-1) for factor in ps.factors)
        tabulation = expansion_set.tabulate_duffy(n, eta, order=order)

        # The lattice i_0 + ... + i_{d-1} <= n, and the degree m_t of the
        # axes before t, which selects the table of axis t.
        sd = len(eta)
        lattice = []
        for t in range(sd):
            lattice.append(gem.JaggedIndex(extent=n + 1, parents=tuple(lattice)))
        lattice = tuple(lattice)
        preceding = [0]
        for t in range(1, sd):
            if t == 1:
                preceding.append(lattice[0])
            else:
                degrees = numpy.minimum(sum(numpy.indices((n + 1,) * t)), n)
                preceding.append(gem.VariableIndex(gem.Indexed(
                    gem.Literal(degrees, dtype=gem.uint_type), lattice[:t])))

        # Each point axis gives its point index, or 0 for a single point.
        point_indices = [ps.factors[axis].indices or (0,) for axis in tabulation.axes]
        tables = {}
        for t, factors in enumerate(tabulation.factors):
            for k, factor in enumerate(factors):
                table = gem.Literal(factor)
                tables[t, k] = gem.Indexed(table, (preceding[t], lattice[t], *point_indices[t]))

        C = scipy.sparse.csr_array(poly_set.get_coeffs()) @ expansion_set.get_duffy_map(n)
        lattice_tabulation = {
            alpha: gem.Sum(gem.Zero(), *(gem.Product(gem.Literal(c), *(tables[t, k_t] for t, k_t in enumerate(k)))
                                         for c, k in terms))
            for alpha, terms in tabulation.terms.items()
        }
        return LatticeTabulation(C, lattice, lattice_tabulation)


def _sparse_rows(C: scipy.sparse.csr_array) -> tuple[numpy.ndarray, numpy.ndarray]:
    width = max(numpy.diff(C.indptr))
    indices = numpy.zeros((C.shape[0], width), dtype=gem.uint_type)
    values = numpy.zeros((C.shape[0], width))
    for row in range(C.shape[0]):
        start, end = C.indptr[row:row+2]
        indices[row, :end-start] = C.indices[start:end]
        values[row, :end-start] = C.data[start:end]
    return indices, values


def basis_transformation(C):
    r"""Return the map from a tabulation of the lattice functions b to the basis :math:`\phi = C b`."""
    C.sum_duplicates()
    rows, columns = C.shape
    r = gem.Index(extent=rows)
    if rows == columns and C.nnz == rows and numpy.array_equal(C.indices, numpy.arange(rows)):
        # A diagonal C scales each lattice function
        diagonal = C.data
        if numpy.all(diagonal == 1):
            return lambda table: table

        def transform(table):
            if isinstance(table, gem.Zero):
                return gem.Zero((rows, *table.shape[1:]))
            tail = gem.indices(len(table.shape) - 1)
            scaled = gem.Product(gem.Indexed(gem.Literal(diagonal), (r,)), gem.Indexed(table, (r, *tail)))
            return gem.ComponentTensor(scaled, (r, *tail))
        return transform

    # Keep C as padded sparse rows, C[r, a] = sum_k values[r, k] Delta(columns[r, k], a),
    # so that delta cancellation can move the rows into the output scatter and
    # the lattice contractions stay sum-factorised.
    indices, values = _sparse_rows(C)
    k = gem.Index(extent=indices.shape[1])
    a = gem.Index(extent=columns)
    column = gem.VariableIndex(gem.Indexed(gem.Literal(indices, dtype=gem.uint_type), (r, k)))
    entry = gem.IndexSum(gem.Product(gem.Indexed(gem.Literal(values), (r, k)), gem.Delta(column, a)), (k,))

    def transform(table):
        if isinstance(table, gem.Zero):
            return gem.Zero((rows, *table.shape[1:]))
        tail = gem.indices(len(table.shape) - 1)
        mapped = gem.IndexSum(gem.Product(entry, gem.Indexed(table, (a, *tail))), (a,))
        return gem.ComponentTensor(mapped, (r, *tail))
    return transform
