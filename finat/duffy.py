"""Sum-factorised tabulation of simplicial elements on collapsed point sets."""


import numpy
import scipy.sparse

import gem
from gem.gem import jagged_lattice, one

from FIAT.bernstein import BernsteinExpansionSet
from FIAT.expansions import DubinerLineExpansionSet, DuffyExpansionSet
from FIAT.reference_element import ufc_simplex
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
            A map from derivative multi-index to a GEM expression with the
            shape of the basis, as in :meth:`basis_evaluation`.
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
            axis = _CollapsedAxis(n, lattice, factor)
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

        # Each lattice function b_L is a product of one-dimensional factors,
        # one per collapsed axis, so the sum over the lattice multi-index L
        # sum-factorises.  The basis is phi_r = sum_L C[r, L] b_L.  Each column
        # of C has a few entries, so C[r, L] = sum_k w[L, k] Delta(r, dof[L, k]).
        C = scipy.sparse.csr_array(poly_set.get_coeffs()) @ expansion_set.get_duffy_map(n)
        dofs, weights = _sparse_rows(C.T.tocsr())
        points = tuple(jagged_lattice(lattice).T)
        shape = tuple(index.extent for index in lattice) + dofs.shape[1:]
        dof_table = numpy.zeros(shape, dtype=gem.uint_type)
        dof_table[points] = dofs
        k = gem.Index(extent=dofs.shape[1])
        r = gem.Index(extent=C.shape[0])
        dof = gem.VariableIndex(gem.Indexed(gem.Literal(dof_table, dtype=gem.uint_type), (*lattice, k)))
        if numpy.all(weights == 1):
            # The lattice functions vanish outside the lattice.
            weight = one
        else:
            weight_table = numpy.zeros(shape)
            weight_table[points] = weights
            weight = gem.Indexed(gem.Literal(weight_table), (*lattice, k))
        entry = gem.IndexSum(gem.Product(weight, gem.Delta(r, dof)), (k,))
        return {alpha: gem.ComponentTensor(gem.IndexSum(gem.Product(entry, table), lattice), (r,))
                for alpha, table in tables.items()}


class _CollapsedAxis:
    """One collapsed coordinate: its lattice index i, the total degree m of
    the preceding lattice indices, and its points."""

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


def _bernstein(axes: list[_CollapsedAxis], n: int, order: int) -> tuple[gem.Node, list[gem.Node]]:
    r"""Tabulate the Bernstein basis as products of line Bernstein polynomials.

    The collapsed coordinates :math:`\eta \in [0, 1]^d` give the barycentric
    coordinates :math:`\lambda_{t+1} = \eta_t \prod_{u>t} (1 - \eta_u)`,
    so the Bernstein polynomial factors as

    .. math:: B^n_\alpha(\lambda) = \prod_{t=0}^{d-1} B^{n-m_t}_{\alpha_{t+1}}(\eta_t),
              \quad m_t = \alpha_{t+2} + \cdots + \alpha_d,

    with the line Bernstein polynomials :math:`B^k_i(\eta)`. The axes start
    at the last coordinate. For example, on a triangle the product is
    :math:`B^n_p(\eta_1) B^{n-p}_q(\eta_0)`. Every factor is a polynomial
    in :math:`\eta`, so the tabulation is regular at the collapsed vertex.
    Lowering a barycentric exponent by one selects a line polynomial of one
    degree less on each preceding axis.
    """
    line_bernstein = BernsteinExpansionSet(ufc_simplex(1))
    values, lower, shifted = [], [], []
    for axis in axes:
        B = numpy.zeros((axis.num_rows + order, n + 1, len(axis.points)),
                        dtype=numpy.result_type(axis.points, 1.0))
        for m in range(min(n + 1, len(B))):
            B[m, :n-m+1] = line_bernstein.tabulate(n - m, axis.points)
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


def _dubiner(axes: list[_CollapsedAxis], n: int, order: int, expansion: DuffyExpansionSet) -> tuple[gem.Node, list[gem.Node]]:
    r"""Tabulate the Dubiner basis as products of line Jacobi polynomials.

    On the unit simplex, the Dubiner polynomial with lattice index
    :math:`(i_0, \dots, i_{d-1})` is the product of Kirby's homogeneous
    factors :math:`T_t^{i_t} h_{i_t}(x_t / T_t)`, with
    :math:`T_t = 1 - x_{t+1} - \cdots - x_{d-1}`. The collapsed coordinates
    :math:`\eta \in [0, 1]^d` of :class:`~.CollapsedTensorProductPointSet`
    satisfy :math:`x_t / T_t = \eta_t` and
    :math:`T_t = \prod_{u>t} (1 - \eta_u)`, so factor :math:`t` contributes
    :math:`h_{i_t}(\eta_t)` on axis :math:`t` and :math:`(1-\eta_u)^{i_t}` on
    every later axis :math:`u`. Thus axis :math:`t` tabulates
    :math:`(1-\eta_t)^{m_t} h_{i_t}(\eta_t)` with
    :math:`m_t = i_0 + \cdots + i_{t-1}`, where the Jacobi weight of
    :math:`h_{i_t}` also depends on :math:`m_t`. For example, on a triangle
    the product is :math:`h_p(\eta_0) (1-\eta_1)^p h_q^{(p)}(\eta_1)`.
    Every factor is a polynomial in :math:`\eta`, so the tabulation is
    regular at the collapsed vertex.
    """
    ref_el = ufc_simplex(1)
    values, derivative, euler, reduced = [], [], [], []
    for t, axis in enumerate(axes):
        eta = axis.points[:, 0]
        h = numpy.zeros((axis.num_rows, n + 1, len(eta)), dtype=numpy.result_type(eta, 1.0))
        if order:
            dh = numpy.zeros_like(h)
        # The line expansion set runs the Dubiner recurrence of the simplex
        # on axis t only, so h agrees with the factors of the simplex basis.
        scale = expansion.get_scale(n) if t == 0 else 1.0
        for m in range(axis.num_rows):
            line = DubinerLineExpansionSet(ref_el, t, m, expansion.variant, scale)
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
