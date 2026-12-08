"""Sum-factorised tabulation of simplicial elements on collapsed point sets."""

import numpy
import scipy.sparse

import gem

from FIAT.expansions import DuffyExpansionSet
from FIAT.reference_element import ufc_simplex
from finat.physically_mapped import MappedTabulation
from finat.point_set import CollapsedTensorProductPointSet, PointSet, PointSingleton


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
        dict
            A map from derivative multi-index to a GEM tensor with the basis
            functions as its first axis and the free indices of ``ps``.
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
        lattice_tabulation = {}
        for alpha, terms in tabulation.terms.items():
            if terms:
                expr = gem.Sum(*(gem.Product(gem.Literal(c), *(tables[t, k_t] for t, k_t in enumerate(k)))
                                 for c, k in terms))
                lattice_tabulation[alpha] = gem.FlattenedTensor(expr, lattice)
            else:
                lattice_tabulation[alpha] = gem.Zero((C.shape[1],))
        return MappedTabulation(basis_transformation(C), lattice_tabulation)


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
    width = max(numpy.diff(C.indptr))
    indices = numpy.zeros((rows, width), dtype=gem.uint_type)
    values = numpy.zeros((rows, width))
    for row in range(rows):
        entries = slice(C.indptr[row], C.indptr[row + 1])
        count = entries.stop - entries.start
        indices[row, :count] = C.indices[entries]
        values[row, :count] = C.data[entries]
    k = gem.Index(extent=width)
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
