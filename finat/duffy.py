r"""Sum-factorised tabulation of simplicial elements on collapsed point sets.

The collapsed coordinates :math:`\eta \in [0, 1]^d` give barycentric coordinates
:math:`\lambda_{k+1} = \eta_k T_k` with :math:`T_k = \prod_{l > k} (1 - \eta_l)`. The
inverse map is singular where :math:`T_k = 0`, so this module only tabulates
polynomials in :math:`\eta`, and never computes :math:`\eta` from :math:`x`.
"""

from abc import ABCMeta, abstractmethod

import numpy
import scipy.sparse

import gem
from gem.jagged import jagged_lattice, simplex_lattice_ranks

from FIAT.bernstein import BernsteinExpansionSet
from FIAT.expansions import DubinerAxisExpansionSet, DuffyExpansionSet
from FIAT.polynomial_set import mis
from FIAT.reference_element import ufc_simplex
from finat.physically_mapped import literal_array, sparse_vecmat
from finat.point_set import CollapsedTensorProductPointSet, PointSet, PointSingleton


class DuffyElement(metaclass=ABCMeta):
    r"""Mixin for scalar elements whose expansion set factors on collapsed coordinates.

    On a :class:`~.CollapsedTensorProductPointSet`, the element tabulates the
    lattice polynomials :math:`\phi` of its :class:`~FIAT.expansions.DuffyExpansionSet`
    as sums of products of one-dimensional tabulations, and maps them to its basis
    :math:`\psi = C \phi` with a sparse matrix :math:`C`. Each subclass tabulates
    one family of lattice polynomials.
    """

    def basis_evaluation(self, order, ps, entity=None, coordinate_mapping=None):
        """Return code for evaluating the element at known points on the
        reference element.

        On a collapsed point set on the reference simplex, the values and first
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
            if entity in {None, (sd, 0)} and order <= 1:
                if order < 0:
                    raise ValueError("Derivative order must be nonnegative")
                if ps.dimension != sd:
                    raise ValueError(f"Expected {sd} collapsed coordinates")
                if self.complex.is_simplex() and numpy.array_equal(ps.vertices, self.cell.vertices):
                    return self._duffy_evaluation(order, ps)
        return super().basis_evaluation(order, ps, entity=entity,
                                        coordinate_mapping=coordinate_mapping)

    def _duffy_evaluation(self, order: int, ps: CollapsedTensorProductPointSet) -> dict[tuple[int, ...], gem.Node]:
        """Tabulate the values and first derivatives on the collapsed grid."""
        poly_set = self._element.get_nodal_basis()
        expansion_set = poly_set.get_expansion_set()
        n = poly_set.get_embedded_degree()
        sd = ps.dimension

        # Use one free element index for the value and all the derivatives.
        P = scipy.sparse.csr_array(poly_set.get_coeffs())
        r = gem.Index(extent=P.shape[0])
        C = P @ expansion_set.get_duffy_map(n)
        value, gradient = self._contract_lattice(C, r, n, ps.factors, expansion_set, order)

        tabulations = {(0,) * sd: gem.ComponentTensor(value, (r,))}
        if order:
            # FIAT maps x to 2 * lambda[1:] - 1. Apply the chain rule for lambda[1:].
            A, _ = expansion_set.affine_mappings[0]
            gradient = sparse_vecmat(gradient, literal_array(A / 2))
            for alpha, derivative in zip(mis(sd, 1), gradient):
                tabulations[alpha] = gem.ComponentTensor(derivative, (r,))
        return tabulations

    @abstractmethod
    def _contract_lattice(self, C: scipy.sparse.csr_array, r: gem.Index, n: int,
                          factors: tuple[PointSet | PointSingleton, ...],
                          expansion_set: DuffyExpansionSet, order: int) -> tuple[gem.Node, list[gem.Node]]:
        """Contract the basis map with the lattice polynomials.

        Parameters
        ----------
        C : scipy.sparse.csr_array
            Map from lattice polynomials to element basis functions.
        r : gem.Index
            Element basis index.
        n : int
            Degree of the lattice polynomials.
        factors : tuple of PointSet or PointSingleton
            Points on each collapsed axis.
        expansion_set : DuffyExpansionSet
            Expansion set of the lattice polynomials.
        order : int
            Zero for values or one for values and first derivatives.

        Returns
        -------
        tuple[gem.Node, list[gem.Node]]
            The values and, for order one, the derivatives with respect to
            each coordinate of the unit simplex.
        """


class BernsteinDuffyElement(DuffyElement):
    """Mixin for elements that expand in Bernstein polynomials."""

    def _contract_lattice(self, C, r, n, factors, expansion_set, order):
        # The first lattice axis is the last collapsed coordinate.
        factors = factors[::-1]
        lattice, axes = _collapse(n, factors)
        entry = _basis_map(C, r, lattice)
        phi = _bernstein(axes)
        gradient = []
        if order:
            # All barycentric derivatives share the lattice of degree n - 1.
            lower, lower_axes = _collapse(n - 1, factors)
            lower_phi = _bernstein(lower_axes)
            # Differentiate the coefficients before evaluating the polynomial.
            # On the unit simplex, the coefficient at gamma of derivative k
            # is n times the difference c[gamma + e_k] - c[gamma + e_0].
            columns = expansion_set.get_barycentric_derivative_indices(n)
            maps = [_basis_map(C[:, indices], r, lower) for indices in columns]
            gradient = [n * gem.IndexSum((entry_k - maps[0]) * lower_phi, lower)
                        for entry_k in maps[1:]]
        return gem.IndexSum(entry * phi, lattice), gradient


class DubinerDuffyElement(DuffyElement):
    """Mixin for elements that expand in Dubiner polynomials."""

    def _contract_lattice(self, C, r, n, factors, expansion_set, order):
        lattice, axes = _collapse(n, factors)
        entry = _basis_map(C, r, lattice)
        phi, dphi = _dubiner(axes, order, expansion_set)
        # Apply the chain rule to the scaled derivatives in collapsed coordinates.
        gradient = []
        previous = gem.Zero()
        for factor, derivative in zip(factors, dphi):
            partial = gem.IndexSum(entry * derivative, lattice)
            gradient.append(partial + previous)
            previous += factor.expression[0] * partial
        return gem.IndexSum(entry * phi, lattice), gradient


def _collapse(n: int, factors: tuple[PointSet | PointSingleton, ...]) -> tuple[tuple[gem.JaggedIndex, ...], list["_CollapsedAxis"]]:
    """Return the lattice indices of degree n and the axes that tabulate them."""
    axes = []
    lattice = ()
    for factor in factors:
        axis = _CollapsedAxis(n, lattice, factor)
        axes.append(axis)
        lattice += (axis.index,)
    return lattice, axes


def _basis_map(C: scipy.sparse.csr_array, r: gem.Index, lattice: tuple[gem.JaggedIndex, ...]) -> gem.Node:
    r"""Express the sparse basis map as a sum of weighted Kronecker deltas.

    .. math:: C_{r,\mathbf p} = \sum_k w_{\mathbf p k} \delta_{r,a_{\mathbf p k}}.

    Parameters
    ----------
    C : scipy.sparse.csr_array
        Map from lattice polynomials to element basis functions.
    r : gem.Index
        Element basis index.
    lattice : tuple of gem.JaggedIndex
        Column index of the map in lexicographic order.

    Returns
    -------
    gem.Node
        Scalar entry of the map with free indices r and the lattice indices.
    """
    # Store the nonzeros of each column at the corresponding lattice point.
    C = C.tocsc()
    width = max(numpy.diff(C.indptr))
    shape = tuple(i.extent for i in lattice) + (width,)
    rows = numpy.zeros(shape, dtype=gem.uint_type)
    weights = numpy.zeros(shape)
    for p, start, end in zip(jagged_lattice(lattice), C.indptr[:-1], C.indptr[1:], strict=True):
        entries = (*p, slice(end - start))
        rows[entries] = C.indices[start:end]
        weights[entries] = C.data[start:end]

    k = gem.Index(extent=width)
    indices = (*lattice, k)
    row = gem.VariableIndex(gem.Literal(rows, dtype=gem.uint_type)[indices])
    entry = gem.Delta(r, row)
    # Omit unit weights only if every column fills its slots.
    if C.nnz != width * C.shape[1] or not numpy.all(C.data == 1):
        entry = gem.Literal(weights)[indices] * entry
    return gem.IndexSum(entry, (k,))


class _CollapsedAxis:
    """The tabulations of one collapsed coordinate.

    Its lattice index i has degree n - m, where m is the total degree on the
    preceding axes.
    """

    def __init__(self, n: int, parents: tuple[gem.Index, ...], ps: PointSet | PointSingleton) -> None:
        self.n = n
        self.index = gem.JaggedIndex(extent=n + 1, parents=parents)
        self.points = ps.points
        self.num_rows = self.index.extent if parents else 1
        self.rows = ()
        if len(parents) < 2:
            indices = (parents[0] if parents else 0, self.index)
        else:
            # Store one row for each pair (m, i). A contraction over the
            # points can then reuse the row for all parents of degree m.
            modes = (*parents, self.index)
            points = jagged_lattice(modes)
            self.rows = tuple(jagged_lattice(modes[:2]).T)
            ranks = simplex_lattice_ranks(modes[:2])
            # The factors must vanish outside the lattice, so read a row of zeros there.
            rows = numpy.full((n + 1,) * len(modes), len(self.rows[0]), dtype=gem.uint_type)
            rows[tuple(points.T)] = ranks[points[:, :-1].sum(axis=1), points[:, -1]]
            indices = (gem.VariableIndex(gem.Literal(rows, dtype=gem.uint_type)[modes]),)
        self.indices = (*indices, *(ps.indices or (0,)))

    def zeros(self) -> numpy.ndarray:
        """Allocate a zero-extended interval tabulation indexed by m, mode and point."""
        return numpy.zeros((self.num_rows, self.index.extent, len(self.points)),
                           dtype=numpy.result_type(self.points, 1.0))

    def indexed(self, tabulation: numpy.ndarray) -> gem.Node:
        """Read tabulation[m, i, point] on this axis."""
        table = tabulation[self.rows]
        if self.rows:
            table = numpy.concatenate((table, numpy.zeros_like(table[:1])))
        return gem.Literal(table)[self.indices]

    def removed_power(self) -> gem.Node:
        """Tabulate the ratio of the values to the reduced values on this axis."""
        parents = self.index.parents
        m = numpy.indices((self.n + 1,) * len(parents)).sum(axis=0)
        ratio = numpy.where(m[..., None] > 0, 1 - self.points[:, 0], 1.0)
        return gem.Literal(ratio)[(*parents, self.indices[-1])]


def _bernstein(axes: list[_CollapsedAxis]) -> gem.Node:
    r"""Tabulate the Bernstein basis as products of Bernstein polynomials on the interval.

    On a triangle, the Bernstein polynomial is

    .. math:: B^n_{pq}(\eta) = B^n_p(\eta_1) B^{n-p}_q(\eta_0).

    In general, the first axis is the last collapsed coordinate, and each
    axis has the degree left over by the preceding axes.  The factors are
    polynomials, so there is no singularity at the collapsed vertex.
    """
    bernstein = BernsteinExpansionSet(ufc_simplex(1))
    values = []
    for axis in axes:
        B = axis.zeros()
        for m in range(axis.num_rows):
            degree = axis.n - m
            B[m, :degree+1] = bernstein.tabulate(degree, axis.points)
        values.append(axis.indexed(B))
    return gem.Product(*values)


def dubiner_factors(expansion_set: DuffyExpansionSet, n: int, t: int, m: int,
                    points: numpy.ndarray, order: int) -> tuple[numpy.ndarray, ...]:
    """Tabulate the interval factors for one preceding total degree.

    Parameters
    ----------
    expansion_set
        Expansion on the simplex.
    n
        Degree of the expansion.
    t
        Axis of the collapsed grid.
    m
        Total degree on earlier axes.
    points
        Points on the unit interval.
    order
        Zero for values or one for values and first derivatives.

    Returns
    -------
    tuple[numpy.ndarray, ...]
        Values, and for order one, derivatives and reduced values.
        Each array has one row for each mode from zero through n - m.
        The reduced values omit one power of one minus the point. If m is
        zero, there is no power to omit and they equal the values.
    """
    scale = expansion_set.get_scale(n) if t == 0 else 1.0
    dubiner = DubinerAxisExpansionSet(ufc_simplex(1), t, m, expansion_set.variant, scale)
    jet = dubiner.tabulate_jet(n - m, points, order)
    base = 1 - points[:, 0]
    weight = base**m
    values = weight * jet[0]
    if not order:
        return values,
    reduced = base**(m - 1) * jet[0] if m else values
    return values, weight * jet[1][..., 0] - m * reduced, reduced


def _dubiner(axes: list[_CollapsedAxis], order: int, expansion_set: DuffyExpansionSet) -> tuple[gem.Node, list[gem.Node]]:
    r"""Tabulate the Dubiner basis as products of its factors on each axis.

    On a triangle, the Dubiner polynomial is

    .. math:: \phi_{pq}(\eta) = h_p(\eta_0) (1-\eta_1)^p h^{(p)}_q(\eta_1).

    In general, axis :math:`t` tabulates :math:`(1-\eta_t)^m h^{(m)}_i(\eta_t)`,
    where :math:`m` is the total degree on the preceding axes.  For the scaled
    derivative :math:`T_k^{-1} \partial_{\eta_k} \phi`, differentiate the entire
    factor on axis :math:`k` and remove one power of :math:`1-\eta` on each later
    axis.  If :math:`m=0` on a later axis, the differentiated factor is zero, so
    the reduced factor can be any finite value.
    This gives polynomial values even where :math:`T_k=0`.

    When the derivatives are also requested, write the values in terms of the
    reduced factors, so that both can share the same contractions.
    """
    A, dA, R = [], [], []
    for t, axis in enumerate(axes):
        factors = (A, dA, R) if order else (A,)
        tables = [axis.zeros() for _ in factors]
        for m in range(axis.num_rows):
            block = dubiner_factors(expansion_set, axis.n, t, m, axis.points, order)
            for table, values in zip(tables, block):
                table[m, :axis.n-m+1] = values
        for factor, table in zip(factors, tables):
            factor.append(axis.indexed(table))

    if order:
        A[1:] = [axis.removed_power() * reduced for axis, reduced in zip(axes[1:], R[1:])]
    derivatives = [gem.Product(*A[:k], derivative, *R[k+1:])
                   for k, derivative in enumerate(dA)]
    return gem.Product(*A), derivatives
