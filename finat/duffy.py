r"""Sum-factorised tabulation of simplicial elements on collapsed point sets.

The collapsed coordinates :math:`\eta \in [0, 1]^d` map to the UFC simplex by
:math:`x_k = \eta_k T_k` with :math:`T_k = \prod_{l > k} (1 - \eta_l)`. The
inverse map is singular where :math:`T_k = 0`, so this module only tabulates
polynomials in :math:`\eta`, and never computes :math:`\eta` from :math:`x`.
"""


import numpy
import scipy.sparse

import gem
from gem.gem import jagged_lattice, one

from FIAT.bernstein import BernsteinExpansionSet
from FIAT.expansions import DubinerAxisExpansionSet, DuffyExpansionSet
from FIAT.reference_element import ufc_simplex
from finat.point_set import CollapsedTensorProductPointSet, PointSet, PointSingleton


class DuffyElement:
    r"""Mixin for scalar elements whose expansion set factors on collapsed coordinates.

    On a :class:`~.CollapsedTensorProductPointSet`, the element tabulates the
    lattice polynomials :math:`\phi` of its :class:`~FIAT.expansions.DuffyExpansionSet`
    as sums of products of one-dimensional tabulations, and maps them to its basis
    :math:`\psi = C \phi` with a sparse matrix :math:`C`.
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

        tabulations = {(0,) * sd: value}
        if order:
            # A maps the reference cell to FIAT's default simplex.
            # The collapsed coordinates parameterise the unit simplex.
            A, _ = expansion_set.affine_mappings[0]
            for j in range(sd):
                alpha = tuple(int(t == j) for t in range(sd))
                tabulations[alpha] = sum((0.5 * A[k, j]) * g for k, g in enumerate(gradient))

        # Each lattice polynomial phi_L is a product of one-dimensional tabulations,
        # so the sum over L factorises.  The basis is psi_r = sum_L C[r, L] phi_L.
        # C is sparse: C[r, L] = sum_k w[L, k] Delta(r, dof[L, k]).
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
        return {alpha: gem.ComponentTensor(gem.IndexSum(gem.Product(entry, tabulation), lattice), (r,))
                for alpha, tabulation in tabulations.items()}


class _CollapsedAxis:
    """The tabulations of one collapsed coordinate.

    Its lattice index i has degree n - m, where m is the total degree on the
    preceding axes.
    """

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

    def indexed(self, tabulation: numpy.ndarray) -> gem.Node:
        """Read tabulation[m, i, point] on this axis."""
        return gem.Literal(tabulation)[self.indices]


def _bernstein(axes: list[_CollapsedAxis], n: int, order: int) -> tuple[gem.Node, list[gem.Node]]:
    r"""Tabulate the Bernstein basis as products of Bernstein polynomials on the interval.

    On a triangle, the Bernstein polynomial is

    .. math:: B^n_{pq}(\eta) = B^n_p(\eta_1) B^{n-p}_q(\eta_0).

    In general, the first axis is the last collapsed coordinate, and each
    axis has the degree left over by the preceding axes.  The gradient
    :math:`\partial_{x_j} B^n_\alpha = n (B^{n-1}_{\alpha-e_{j+1}} - B^{n-1}_{\alpha-e_0})`
    is a product of the same factors at degree :math:`n - 1`.  The factors
    are polynomials, so there is no singularity at the collapsed vertex.
    """
    bernstein = BernsteinExpansionSet(ufc_simplex(1))
    values, lower, shifted = [], [], []
    for axis in axes:
        B = numpy.zeros((axis.num_rows + order, n + 1, len(axis.points)),
                        dtype=numpy.result_type(axis.points, 1.0))
        for m in range(min(n + 1, len(B))):
            B[m, :n-m+1] = bernstein.tabulate(n - m, axis.points)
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
    r"""Tabulate the Dubiner basis as products of its factors on each axis.

    On a triangle, the Dubiner polynomial is

    .. math:: \phi_{pq}(\eta) = h_p(\eta_0) (1-\eta_1)^p h^{(p)}_q(\eta_1).

    In general, axis :math:`t` tabulates :math:`(1-\eta_t)^m h^{(m)}_i(\eta_t)`,
    where :math:`m` is the total degree on the preceding axes.  The chain rule
    through :math:`\eta` divides by :math:`T`, so the gradient instead
    differentiates Kirby's homogeneous :math:`H_i(x, T) = T^i h_i(x / T)` before
    the collapse, which removes one power of :math:`1-\eta` on the later axes.
    Each tabulated factor is a polynomial, so it has no singularity at the collapsed vertex.
    """
    ref_el = ufc_simplex(1)
    values, derivative, euler, reduced = [], [], [], []
    for t, axis in enumerate(axes):
        eta = axis.points[:, 0]
        h = numpy.zeros((axis.num_rows, n + 1, len(eta)), dtype=numpy.result_type(eta, 1.0))
        if order:
            dh = numpy.zeros_like(h)
        # This is the Dubiner recurrence of the simplex, restricted to axis t.
        scale = expansion.get_scale(n) if t == 0 else 1.0
        for m in range(axis.num_rows):
            dubiner = DubinerAxisExpansionSet(ref_el, t, m, expansion.variant, scale)
            jet = dubiner.tabulate_jet(n - m, axis.points, order)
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
