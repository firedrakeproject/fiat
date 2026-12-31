# Copyright (C) 2008-2012 Robert C. Kirby (Texas Tech University)
#
# This file is part of FIAT (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

# polynomial sets
# basic interface:
# -- defined over some reference element
# -- need to be able to tabulate (jets)
# -- type of entry: could by scalar, numpy array, or object-value
#    (such as symmetric tensors, as long as they can be converted <-->
#    with 1d arrays)
# Don't need the "Polynomial" class we had before, provided that
# we have an interface for defining sets of functionals (moments against
# an entire set of polynomials)

import math
import numpy
from itertools import chain
from FIAT import expansions
from FIAT.reference_element import Cell


def mis(m, n):
    """Returns all m-tuples of nonnegative integers that sum up to n."""
    if m == 1:
        return [(n,)]
    elif n == 0:
        return [(0,) * m]
    else:
        return [(n - i,) + foo
                for i in range(n + 1)
                for foo in mis(m - 1, i)]


# We order coeffs by C_{i,j,k}
# where i is the index into the polynomial set,
# j may be an empty tuple (scalar polynomials)
#   or else a vector/tensor
# k is the expansion function
# so if I have all bfs at a given point x in an array bf,
# then dot(coeffs, bf) gives the array of bfs
class PolynomialSet(object):
    """Implements a set of polynomials as linear combinations of an
    expansion set over a reference element.
    ref_el: the reference element
    degree: an order labeling the space
    embedded degree: the degree of polynomial expansion basis that
         must be used to evaluate this space
    coeffs: A numpy array containing the coefficients of the expansion
         basis for each member of the set.  Coeffs is ordered by
         coeffs[i,j,k] where i is the label of the member, k is
         the label of the expansion function, and j is a (possibly
         empty) tuple giving the index for a vector- or tensor-valued
         function.
    """
    def __init__(self, ref_el, degree, embedded_degree, expansion_set, coeffs):
        self.ref_el = ref_el
        self.num_members = coeffs.shape[0]
        self.degree = degree
        self.embedded_degree = embedded_degree
        self.expansion_set = expansion_set
        self.coeffs = coeffs

    def tabulate_new(self, pts):
        return numpy.dot(self.coeffs,
                         self.expansion_set.tabulate(self.embedded_degree, pts))

    def tabulate(self, pts, jet_order=0):
        """Returns the values of the polynomial set."""
        base_vals = self.expansion_set._tabulate(self.embedded_degree, pts, order=jet_order)
        result = {alpha: numpy.tensordot(self.coeffs, base_vals[alpha], axes=(-1, 0)) for alpha in base_vals}
        return result

    def get_expansion_set(self):
        return self.expansion_set

    def get_coeffs(self):
        return self.coeffs

    def get_num_members(self):
        return self.num_members

    def get_degree(self):
        return self.degree

    def get_embedded_degree(self):
        return self.embedded_degree

    def get_dmats(self, cell=0):
        return self.expansion_set.get_dmats(self.embedded_degree, cell=cell)

    def get_reference_element(self):
        return self.ref_el

    def get_shape(self):
        """Returns the shape of phi(x), where () corresponds to
        scalar (2,) a vector of length 2, etc"""
        return self.coeffs.shape[1:-1]

    def recombine(self, coefficients: numpy.ndarray) -> "PolynomialSet":
        """Return a polynomial set formed from linear combinations.

        Parameters
        ----------
        coefficients : numpy.ndarray
            A matrix whose rows contain the coefficients of the new
            polynomials in the current polynomial basis.

        Returns
        -------
        PolynomialSet
            A polynomial set with the same reference element, degree,
            expansion set, and value shape as this set.
        """
        coefficients = numpy.asarray(coefficients)
        if coefficients.ndim != 2 or coefficients.shape[1] != len(self):
            raise ValueError("Polynomial recombination must have one column per polynomial")
        new_coeffs = numpy.tensordot(coefficients, self.coeffs, axes=(1, 0))
        return PolynomialSet(self.ref_el, self.degree, self.embedded_degree,
                             self.expansion_set, new_coeffs)

    def take(self, items):
        """Extracts subset of polynomials given by items."""
        new_coeffs = numpy.take(self.get_coeffs(), items, 0)
        return PolynomialSet(self.ref_el, self.degree, self.embedded_degree,
                             self.expansion_set, new_coeffs)

    def __add__(self, other: "PolynomialSet") -> "PolynomialSet":
        """Form the sum of two polynomial spaces.

        Parameters
        ----------
        other : PolynomialSet
            Polynomials in the same expansion with the same value shape.

        Returns
        -------
        PolynomialSet
            A basis of the sum, with linear dependencies removed.
        """
        if not isinstance(other, PolynomialSet):
            return NotImplemented
        if self.get_shape() != other.get_shape():
            raise ValueError("Polynomial spaces must have the same value shape")
        return polynomial_set_union_normalized(self, other)

    def __len__(self):
        return self.num_members


class ONPolynomialSet(PolynomialSet):
    """Constructs an orthonormal basis out of expansion set by having an
    identity matrix of coefficients.  Can be used to specify ON bases
    for vector- and tensor-valued sets as well.
    """
    def __init__(self, ref_el, degree, shape=(), **kwargs):
        expansion_set = expansions.ExpansionSet(ref_el, **kwargs)
        num_components = numpy.prod(shape, dtype=int)
        num_exp_functions = expansion_set.get_num_members(degree)
        num_members = num_components * num_exp_functions
        embedded_degree = degree

        # set up coefficients
        if shape == ():
            coeffs = numpy.eye(num_members)
        else:
            coeffs = numpy.zeros((num_members, *shape, num_exp_functions))
            cur = 0
            exp_bf = range(num_exp_functions)
            for idx in numpy.ndindex(shape):
                cur_bf = range(cur, cur+num_exp_functions)
                coeffs[(cur_bf, *idx, exp_bf)] = 1.0
                cur += num_exp_functions

        super().__init__(ref_el, degree, embedded_degree, expansion_set, coeffs)


class HypercubePolynomialSet(PolynomialSet):
    r"""Scalar polynomials :math:`\mathcal{P}_r` of bounded total degree on the cube."""

    def __init__(self, ref_el: Cell, degree: int) -> None:
        if degree < 0:
            raise ValueError("The degree of the polynomial space must be nonnegative")
        expansion = expansions.HypercubeExpansionSet(ref_el)
        super().__init__(expansion.ref_el, degree, degree, expansion, numpy.eye(expansion.get_num_members(degree)))


def grad(poly_set: PolynomialSet, grad_degree: int | None = None) -> PolynomialSet:
    """Differentiate each scalar polynomial on each cell.

    Parameters
    ----------
    poly_set : PolynomialSet
        Scalar polynomials on a cell or macrocell.
    grad_degree : int | None
        Expansion degree of the gradients. Defaults to one degree lower,
        or the lowest degree available in the expansion.

    Returns
    -------
    PolynomialSet
        The gradients of the input polynomials.
    """
    ref_el = poly_set.get_reference_element()
    if poly_set.get_shape():
        raise ValueError("The gradient requires scalar polynomials")
    expansion = poly_set.get_expansion_set()
    degree = poly_set.get_embedded_degree()
    cell_node_map = expansion.get_cell_node_map(degree)
    if ref_el.is_macrocell():
        expansion = expansion.discontinuous()

    if grad_degree is None:
        grad_degree = max(degree-1, expansion.min_degree)
    if grad_degree < expansion.min_degree:
        raise NotImplementedError(f"The expansion has no basis of degree {grad_degree}")

    grad_node_map = expansion.get_cell_node_map(grad_degree)
    coeffs = poly_set.get_coeffs()
    shape = (len(poly_set), ref_el.get_spatial_dimension(), expansion.get_num_members(grad_degree))
    gradients = numpy.empty(shape, dtype=numpy.result_type(coeffs, float))
    for cell in range(len(cell_node_map)):
        D = expansion.get_dmats(degree, cell=cell, grad_degree=grad_degree)
        cell_coeffs = coeffs[:, cell_node_map[cell]]
        gradients[..., grad_node_map[cell]] = numpy.moveaxis(D @ cell_coeffs.T, -1, 0)
    return PolynomialSet(ref_el, max(poly_set.get_degree() - 1, 0), grad_degree, expansion, gradients)


def koszul(poly_set: PolynomialSet, origin: numpy.ndarray | None = None) -> PolynomialSet:
    r"""Contract each polynomial differential form with the position vector.

    Parameters
    ----------
    poly_set : PolynomialSet
        Scalar top forms or vector proxies of 2-forms in three dimensions.
    origin : numpy.ndarray | None
        Origin of the position vector.

    Returns
    -------
    PolynomialSet
        The Koszul images of the input polynomials. In three dimensions,
        1-forms have covariant proxies and 2-forms have contravariant proxies.
    """
    ref_el = poly_set.get_reference_element()
    dim = ref_el.get_spatial_dimension()
    shape = poly_set.get_shape()
    if shape != () and (dim, shape) != (3, (3,)):
        raise ValueError("Expected scalar top forms or vector proxies of 2-forms in three dimensions")
    expansion = poly_set.get_expansion_set()
    degree = poly_set.get_embedded_degree() + 1
    cell_node_map = expansion.get_cell_node_map(degree-1)
    koszul_node_map = expansion.get_cell_node_map(degree)
    values = poly_set.get_coeffs()
    coeffs = numpy.empty((len(poly_set), dim, expansion.get_num_members(degree)),
                         dtype=numpy.result_type(values, float))
    for cell in range(len(cell_node_map)):
        X = expansion.get_xmats(degree-1, cell=cell, origin=origin)
        cell_values = values[..., cell_node_map[cell]]
        if shape == ():
            if dim == 2:
                X = numpy.stack((-X[1], X[0]))
            product = X @ cell_values.T
        else:
            x, y, z = X
            u, v, w = cell_values.transpose(1, 2, 0)
            product = numpy.stack((z @ v - y @ w, x @ w - z @ u, y @ u - x @ v))
        coeffs[..., koszul_node_map[cell]] = numpy.moveaxis(product, -1, 0)
    return PolynomialSet(ref_el, poly_set.get_degree() + 1, degree, expansion, coeffs)


def perp(poly_set: PolynomialSet) -> PolynomialSet:
    """Map each planar vector polynomial :math:`(u, v)` to :math:`(-v, u)`.

    Parameters
    ----------
    poly_set : PolynomialSet
        Vector polynomials with two components.

    Returns
    -------
    PolynomialSet
        Rotated vector polynomials.
    """
    if poly_set.get_shape() != (2,):
        raise ValueError("Rotation requires two components")
    x, y = numpy.moveaxis(poly_set.get_coeffs(), 1, 0)
    return PolynomialSet(poly_set.get_reference_element(), poly_set.get_degree(), poly_set.get_embedded_degree(),
                         poly_set.get_expansion_set(), numpy.stack((-y, x), axis=1))


def project(f, U, Q):
    """Computes the expansion coefficients of f in terms of the members of
    a polynomial set U.  Numerical integration is performed by
    quadrature rule Q.
    """
    pts = Q.get_points()
    wts = Q.get_weights()
    f_at_qps = [f(x) for x in pts]
    U_at_qps = U.tabulate(pts)
    coeffs = numpy.array([sum(wts * f_at_qps * phi) for phi in U_at_qps])
    return coeffs


def form_matrix_product(mats, alpha):
    """Forms product over mats[i]**alpha[i]"""
    m = mats[0].shape[0]
    result = numpy.eye(m)
    for i in range(len(alpha)):
        for j in range(alpha[i]):
            result = numpy.dot(mats[i], result)
    return result


def spanning_basis(A, nullspace=False, rtol=1e-10):
    """Construct a basis that spans the rows of A via SVD.
    """
    Aflat = A.reshape(A.shape[0], -1)
    u, sig, vt = numpy.linalg.svd(Aflat, full_matrices=True)
    atol = rtol * (sig[0] + 1)
    num_sv = len([s for s in sig if abs(s) > atol])
    basis = vt[num_sv:] if nullspace else vt[:num_sv]
    return numpy.reshape(basis, (-1, *A.shape[1:]))


def TaylorConstrainedPolynomialSet(poly_set, constraints):
    r"""Return the subspace whose specified point values follow from support jets.

    The members :math:`p` of the subspace satisfy

    .. math::

        p(x) = \frac{1}{n} \sum_z \sum_{k} c_k \sum_{|\alpha| = k}
        \frac{(x - z)^\alpha}{\alpha!} \partial^\alpha p(z),

    where :math:`z` ranges over the :math:`n` supplied support points for :math:`x`.

    Parameters
    ----------
    poly_set : PolynomialSet
        A scalar-valued polynomial set.
    constraints : mapping of point tuples to (support_pts, weights) pairs
        Map each constrained point to its support points and the weights
        :math:`c_k` of the terms of order :math:`k` in the Taylor expansions
        about those points. Average the weighted expansions over the
        support points to determine the constrained value.

    Returns
    -------
    PolynomialSet
        The subspace of ``poly_set`` that satisfies all point constraints.
    """
    ref_el = poly_set.get_reference_element()
    sd = ref_el.get_spatial_dimension()
    points = set()
    order = 0
    for point, (support_pts, weights) in constraints.items():
        points.add(point)
        points.update(map(tuple, support_pts))
        order = max(order, len(weights) - 1)
    points = sorted(points)
    point_indices = {pt: i for i, pt in enumerate(points)}
    tab = poly_set.tabulate(points, order)
    rows = []
    for point, (support_pts, weights) in constraints.items():
        indices = [point_indices[tuple(pt)] for pt in support_pts]
        support_pts = numpy.asarray(support_pts)
        constraint = tab[(0,) * sd][:, point_indices[point]].copy()
        for k, c in enumerate(weights):
            for alpha in mis(sd, k):
                factors = numpy.prod((point - support_pts) ** alpha, axis=1)
                factors *= c / (len(support_pts) * numpy.prod([math.factorial(a) for a in alpha]))
                constraint -= numpy.dot(tab[alpha][:, indices], factors)
        rows.append(constraint)

    basis = spanning_basis(numpy.array(rows), nullspace=True)
    return poly_set.recombine(basis)


def polynomial_set_union_normalized(A, B):
    """Given polynomial sets A and B, constructs a new polynomial set
    whose span is the same as that of span(A) union span(B).  It may
    not contain any of the same members of the set, as we construct a
    span via SVD.
    """
    new_coeffs = construct_new_coeffs(A.get_reference_element(), A, B)

    deg = max(A.get_degree(), B.get_degree())
    em_deg = max(A.get_embedded_degree(), B.get_embedded_degree())
    coeffs = spanning_basis(new_coeffs)
    return PolynomialSet(A.get_reference_element(),
                         deg,
                         em_deg,
                         A.get_expansion_set(),
                         coeffs)


def construct_new_coeffs(ref_el, A, B):
    """Express both sets of generators in the higher-degree expansion."""
    if A.get_expansion_set() != B.get_expansion_set():
        raise ValueError("Polynomial spaces must use the same expansion")
    if A.get_embedded_degree() == B.get_embedded_degree():
        return numpy.concatenate((A.coeffs, B.coeffs), axis=0)

    lower, higher = sorted((A, B), key=PolynomialSet.get_embedded_degree)
    indices = lower.expansion_set.get_embedding(lower.embedded_degree, higher.embedded_degree)
    coeffs = numpy.zeros((*lower.coeffs.shape[:-1], higher.coeffs.shape[-1]), dtype=lower.coeffs.dtype)
    coeffs[..., indices] = lower.coeffs
    return numpy.concatenate((coeffs, higher.coeffs), axis=0)


class ONSymTensorPolynomialSet(PolynomialSet):
    """Constructs an orthonormal basis for symmetric-tensor-valued
    polynomials on a reference element.
    """
    def __init__(self, ref_el, degree, size=None, **kwargs):
        expansion_set = expansions.ExpansionSet(ref_el, **kwargs)

        sd = ref_el.get_spatial_dimension()
        if size is None:
            size = sd

        shape = (size, size)
        num_exp_functions = expansion_set.get_num_members(degree)
        num_components = size * (size + 1) // 2
        num_members = num_components * num_exp_functions
        embedded_degree = degree

        # set up coefficients for symmetric tensors
        coeffs = numpy.zeros((num_members, *shape, num_exp_functions))
        cur = 0
        exp_bf = range(num_exp_functions)
        for i, j in numpy.ndindex(shape):
            if i > j:
                continue
            cur_bf = range(cur, cur+num_exp_functions)
            coeffs[cur_bf, i, j, exp_bf] = 1.0
            coeffs[cur_bf, j, i, exp_bf] = 1.0
            cur += num_exp_functions

        super().__init__(ref_el, degree, embedded_degree, expansion_set, coeffs)


class TracelessTensorPolynomialSet(PolynomialSet):
    """Constructs an orthonormal basis for traceless-tensor-valued
    polynomials on a reference element.
    """
    def __init__(self, ref_el, degree, size=None, **kwargs):
        expansion_set = expansions.ExpansionSet(ref_el, **kwargs)

        sd = ref_el.get_spatial_dimension()
        if size is None:
            size = sd

        shape = (size, size)
        num_exp_functions = expansion_set.get_num_members(degree)
        num_components = size * size - 1
        num_members = num_components * num_exp_functions
        embedded_degree = degree

        # set up coefficients for traceless tensors
        coeffs = numpy.zeros((num_members, *shape, num_exp_functions))
        cur = 0
        exp_bf = range(num_exp_functions)
        for i, j in numpy.ndindex(shape):
            if i == size-1 and j == size-1:
                continue
            cur_bf = range(cur, cur+num_exp_functions)
            coeffs[cur_bf, i, j, exp_bf] = 1.0
            if i == j:
                coeffs[cur_bf, -1, -1, exp_bf] = -1.0
            cur += num_exp_functions

        super().__init__(ref_el, degree, embedded_degree, expansion_set, coeffs)


def make_bubbles(ref_el, degree, codim=0, shape=(), scale="L2 piola"):
    """Construct a polynomial set with codim bubbles up to the given degree.
    """
    poly_set = ONPolynomialSet(ref_el, degree, shape=shape, scale=scale, variant="bubble")
    if ref_el.get_spatial_dimension() == 0:
        return poly_set

    entity_ids = expansions.polynomial_entity_ids(ref_el, degree, continuity="C0")
    sd = ref_el.get_spatial_dimension()
    dim = sd - codim
    indices = list(chain(*entity_ids[dim].values()))
    if shape != ():
        ncomp = numpy.prod(shape, dtype=int)
        dimPk = poly_set.get_num_members() // ncomp
        indices = list((numpy.array(indices)[:, None] + dimPk * numpy.arange(ncomp)[None, :]).flat)
    poly_set = poly_set.take(indices)
    return poly_set
