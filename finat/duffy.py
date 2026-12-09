"""Sum-factorised tabulation of simplicial elements on collapsed point sets."""

from functools import cached_property

import numpy
import scipy.sparse

import gem
from gem.gem import one
from gem.jagged import simplex_lattice_ranks
from gem.optimise import remove_componenttensors

from FIAT.bernstein import BernsteinExpansionSet
from FIAT.expansions import DubinerLineExpansionSet, DuffyExpansionSet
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

    def duffy_evaluation(self, order: int, ps: CollapsedTensorProductPointSet) -> LatticeTabulation:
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
        sd = self.cell.get_spatial_dimension()
        if order < 0:
            raise ValueError("Derivative order must be nonnegative")
        if order > 1:
            raise NotImplementedError("Collapsed tabulation supports values and first derivatives")
        if len(ps.factors) != sd:
            raise ValueError(f"Expected {sd} collapsed coordinates")
        if self.complex.is_macrocell():
            raise NotImplementedError("Collapsed tabulation requires a single simplex")

        bernstein = isinstance(expansion_set, BernsteinExpansionSet)
        points = reversed(ps.factors) if bernstein else ps.factors
        axes = []
        lattice = ()
        for factor in points:
            axis = _LatticeAxis(n, lattice, factor)
            axes.append(axis)
            lattice += (axis.index,)

        if bernstein:
            value, gradient = _bernstein(axes, n, order)
        else:
            value, gradient = _dubiner(axes, n, order, expansion_set)

        tables = {(0,) * sd: value}
        if order:
            # A maps the reference cell to FIAT's default simplex.
            # The collapsed coordinates parameterise the unit simplex.
            A, _ = expansion_set.affine_mappings[0]
            for j in range(sd):
                alpha = tuple(int(t == j) for t in range(sd))
                tables[alpha] = sum((0.5 * A[k, j]) * g for k, g in enumerate(gradient))

        C = scipy.sparse.csr_array(poly_set.get_coeffs()) @ expansion_set.get_duffy_map(n)
        return LatticeTabulation(C, lattice, tables)


class _LatticeAxis:
    """One basis index i, the total preceding degree m, and one point axis."""

    def __init__(self, n: int, parents: tuple[gem.Index, ...], points: PointSet | PointSingleton) -> None:
        self.index = gem.JaggedIndex(extent=n + 1, parents=parents)
        self.points = points.points
        self.num_rows = n + 1 if parents else 1
        if len(parents) < 2:
            m = parents[0] if parents else 0
        else:
            degrees = numpy.minimum(sum(numpy.indices((n + 1,) * len(parents))), n)
            m = gem.VariableIndex(gem.Literal(degrees, dtype=gem.uint_type)[parents])
        self.indices = (m, self.index, *(points.indices or (0,)))

    def indexed(self, table: numpy.ndarray) -> gem.Node:
        """Read table[m, i, point] on this axis."""
        return gem.Literal(table)[self.indices]


def _bernstein(axes: list[_LatticeAxis], n: int, order: int) -> tuple[gem.Node, list[gem.Node]]:
    r"""Tensorize the interval Bernstein basis, starting at the last coordinate.

    On a triangle with collapsed coordinates :math:`(u,v)` the product is
    :math:`B_p^n(v) B_q^{n-p}(u)`. Lowering a barycentric exponent by one
    selects an interval polynomial of one degree less on each preceding axis.
    """
    interval = BernsteinExpansionSet(ufc_simplex(1))
    values, lower, shifted = [], [], []
    for axis in axes:
        B = numpy.zeros((axis.num_rows + order, n + 1, len(axis.points)),
                        dtype=numpy.result_type(axis.points, 1.0))
        for m in range(min(n + 1, len(B))):
            B[m, :n-m+1] = interval.tabulate(n - m, axis.points)
        values.append(axis.indexed(B[:axis.num_rows]))
        if order:
            # B_i^(n-1-m) and B_(i-1)^(n-1-m), with out-of-range modes zero.
            lower.append(axis.indexed(B[1:]))
            shift = numpy.zeros_like(B[1:])
            shift[:, 1:] = B[1:, :-1]
            shifted.append(axis.indexed(shift))

    gradient = []
    if order:
        # d_k B_alpha^n = n (B_(alpha-e_{k+1})^(n-1) - B_(alpha-e_0)^(n-1)).
        origin = gem.Product(*lower)
        for t in reversed(range(len(axes))):
            vertex = gem.Product(*lower[:t], shifted[t], *values[t+1:])
            gradient.append(n * vertex - n * origin)
    return gem.Product(*values), gradient


def _dubiner(axes: list[_LatticeAxis], n: int, order: int, expansion: DuffyExpansionSet) -> tuple[gem.Node, list[gem.Node]]:
    r"""Tensorize Kirby's homogeneous Jacobi factors on the collapsed grid.

    Each factor :math:`T^i h_i(x_t/T)` contributes :math:`h_i(\eta_t)`
    on axis :math:`t` and :math:`(1-\eta)^i` on every later axis. Thus
    axis :math:`t` carries a total power :math:`m = i_0 + \cdots + i_{t-1}`.
    For example, on a triangle the product is
    :math:`h_p(u) (1-v)^p h_q^{(p)}(v)`.
    """
    interval = ufc_simplex(1)
    values, derivative, euler, reduced = [], [], [], []
    for t, axis in enumerate(axes):
        eta = axis.points[:, 0]
        h = numpy.zeros((axis.num_rows, n + 1, len(eta)), dtype=numpy.result_type(eta, 1.0))
        if order:
            dh = numpy.zeros_like(h)
        scale = expansion.get_scale(n) if t == 0 else 1.0
        for m in range(axis.num_rows):
            line = DubinerLineExpansionSet(interval, t, m, expansion.variant, scale)
            jet = line.tabulate_jet(n - m, axis.points, order)
            h[m, :n-m+1] = jet[0]
            if order:
                dh[m, :n-m+1] = jet[1][..., 0]

        m = numpy.arange(axis.num_rows)[:, None, None]
        w = (1 - eta)**m
        values.append(axis.indexed(w * h))
        if order:
            i = numpy.arange(n + 1)[:, None]
            derivative.append(axis.indexed(w * dh))
            euler.append(axis.indexed(w * (eta * dh - i * h)))
            # A derivative on a preceding axis has m >= 1 and removes one power.
            lower_power = numpy.zeros_like(h)
            lower_power[1:] = w[:-1] * h[1:]
            reduced.append(axis.indexed(lower_power))

    gradient = []
    if order:
        # Before collapsing, the t-th polynomial is T^i h_i(x_t/T),
        # T = 1 - sum(x[t+1:]). Differentiating it removes a power of T
        # from the later factors and contributes h' for k=t, eta h' - i h for k>t.
        transverse = gem.Zero()
        for k in range(len(axes)):
            gradient.append(transverse + gem.Product(*values[:k], derivative[k], *reduced[k+1:]))
            transverse += gem.Product(*values[:k], euler[k], *reduced[k+1:])
    return gem.Product(*values), gradient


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
