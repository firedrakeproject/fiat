# Copyright (C) 2008 Robert C. Kirby (Texas Tech University)
#
# This file is part of FIAT (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Principal orthogonal expansion functions as defined by Karniadakis
and Sherwin.  These are parametrized over a reference element so as
to allow users to get coordinates that they want."""

import numpy
import math
import scipy.sparse
from FIAT import reference_element, jacobi
from FIAT.precision import calibrate_tolerance


def morton_index2(p, q=0):
    return (p + q) * (p + q + 1) // 2 + q


def morton_index3(p, q=0, r=0):
    return (p + q + r)*(p + q + r + 1)*(p + q + r + 2)//6 + (q + r)*(q + r + 1)//2 + r


def _dubiner_ids(dim, degree):
    """Number the modes of degree p in the first dim-1 coordinates, and their extensions to dim, for each p."""
    from FIAT.polynomial_set import mis

    morton = (lambda: 0, lambda p: p, morton_index2, morton_index3)
    indices = [mis(dim-1, p) for p in range(degree+1 if dim > 1 else 1)]
    X_ids = [numpy.array([morton[dim-1](*index) for index in group]) for group in indices]
    Y_ids = [numpy.array([morton[dim](*index, q) for index in group for q in range(degree-p+1)])
             for p, group in enumerate(indices)]
    return (X_ids, Y_ids)


def _dubiner_xmats(dim: int, degree: int) -> numpy.ndarray:
    """Return coordinate multiplication on the UFC simplex.

    Parameters
    ----------
    dim : int
        Simplex dimension.
    degree : int
        Maximum degree of the output modes.

    Returns
    -------
    numpy.ndarray
        Symmetric matrices of coordinate products truncated to the output space.
    """
    X = numpy.zeros((0, 1, 1))
    for d in range(1, dim+1):
        # Each mode is a mode of degree p in the first d-1 coordinates times
        # a Jacobi polynomial of degree q in the last one. Group modes by p.
        X_ids, Y_ids = _dubiner_ids(d, degree)
        R = [jacobi.alpha_raising_matrix(2*p+d-1, degree-p+1) for p in range(len(X_ids))]

        size = math.comb(degree+d, d)
        Y = numpy.zeros((d, size, size))
        for p, (i, j) in enumerate(zip(X_ids, Y_ids)):
            # Use the adjoint to lower alpha and multiply by (1-y).
            weight = R[p].T @ R[p]
            Y[-1, j[:, None], j] = numpy.kron(numpy.eye(len(i)), numpy.eye(len(weight)) - weight)

            # Multiply the first d-1 coordinates by (1-y). By orthogonality,
            # they change p by at most one.
            Y[:-1, j[:, None], j] = numpy.kron(X[:, i[:, None], i], weight)
            if p > 0:
                # Raise alpha by two when p increases by one.
                raise_twice = (jacobi.alpha_raising_matrix(2*p+d-2, degree-p+2) @ R[p-1])[:-1]
                block = numpy.kron(X[:, i[:, None], X_ids[p-1]], raise_twice)
                Y[:-1, j[:, None], Y_ids[p-1]] = block
                Y[:-1, Y_ids[p-1][:, None], j] = block.transpose(0, 2, 1)
        X = Y
    return X


def _dubiner_dmats(dim, degree):
    """Return D such that d/dx_i phi_k = sum_j D[i, j, k] phi_j on the UFC simplex.

    Add one coordinate y at a time. Each mode is X_p(x, y) R_q(y), where
    X_p = (1-y)**p phi_p(x/(1-y)) extends a mode phi_p of degree p, and R_q is
    the orthonormal Jacobi polynomial with weight (1-y)**alpha, alpha = 2p+d-1.
    The chain rule gives the gradient of X_p in terms of the modes with r < p,

        grad X_p = sum_r C[r, p] (1-y)**(p-1-r) X_r.

    The modes with X_r have alpha = 2r+d-1. To expand (1-y)**(p-1-r) R_q in
    them, lower alpha by two p-r times, and multiply by (1-y) all but one time.
    """
    D = numpy.zeros((0, 1, 1))
    for d in range(1, dim+1):
        X_ids, Y_ids = _dubiner_ids(d, degree)
        # The y-derivative of X_p is (1-y)**(p-1) (x . grad(phi_p) - p phi_p).
        # The modes of degree p cancel.
        euler = (_dubiner_xmats(d-1, degree) @ D).sum(axis=0)
        C = numpy.concatenate([D, euler[None]])
        S = [jacobi.alpha_lowering_isometry(2*p+d-1, degree-p) for p in range(len(X_ids)-1)]

        size = math.comb(degree+d, d)
        Y = numpy.zeros((d, size, size))
        for r, i in enumerate(Y_ids):
            alpha = 2*r + d - 1
            num_modes = degree - r + 1
            # Differentiate R_q.
            dR = jacobi.derivative_matrix(alpha, num_modes)
            Y[-1, i[:, None], i] = numpy.kron(numpy.eye(len(X_ids[r])), dR)
            # Lower alpha by two without multiplying by (1-y).
            W = jacobi.alpha_lowering_matrix(alpha, num_modes)
            W = W @ jacobi.alpha_lowering_matrix(alpha+1, num_modes)[:, :-1]
            # Differentiate X_p.
            for p in range(r+1, len(X_ids)):
                if p > r+1:
                    W = W @ S[p-1]
                Y[:, i[:, None], Y_ids[p]] = numpy.kron(C[:, X_ids[r][:, None], X_ids[p]], W)
        D = Y
    return D


def _dubiner_variant_coefficients(dim, degree, variant):
    """Return V such that phi_k = sum_j V[j, k] psi_j, with psi_j in the orthogonal basis.

    Add one coordinate y at a time, as in _dubiner_dmats. A mode of the variant
    with index p in the first d-1 coordinates has components of degree r <= p.
    To extend them by (1-y)**(p-r), lower alpha by two and multiply by (1-y)
    p-r times.
    """
    coefficients = integrated_jrc if variant == "bubble" else jrc
    V = numpy.ones((1, 1))
    for d in range(1, dim+1):
        X_ids, Y_ids = _dubiner_ids(d, degree)
        S = [jacobi.alpha_lowering_isometry(2*p+d-1, degree-p) for p in range(len(X_ids)-1)]
        # Expand the Jacobi polynomials of the variant in the orthonormal ones.
        F = []
        for p in range(len(X_ids)):
            num_modes = degree - p + 1
            R = jacobi.alpha_raising_matrix(2*p+d-1, num_modes)
            x = numpy.eye(num_modes) - 2 * R.T @ R
            alpha, beta = dubiner_weights(d-1, p, variant)
            f = numpy.zeros((num_modes, num_modes))
            f[0, 0] = 1 / math.sqrt(2*p + d)
            for q in range(num_modes-1):
                a, b, c = coefficients(alpha, beta, q)
                f[:, q+1] = a * (x @ f[:, q]) + b * f[:, q]
                if q > 0:
                    f[:, q+1] -= c * f[:, q-1]
            F.append(f * [math.sqrt(dubiner_norm2(d-1, p, q, variant)) for q in range(num_modes)])

        size = math.comb(degree+d, d)
        Y = numpy.zeros((size, size))
        for r, i in enumerate(Y_ids):
            W = numpy.eye(degree-r+1)
            for p in range(r, len(X_ids)):
                if p > r:
                    W = W @ S[p-1]
                Y[i[:, None], Y_ids[p]] = numpy.kron(V[X_ids[r][:, None], X_ids[p]], W @ F[p])
        V = Y
    return V


def jrc(a, b, n):
    """Jacobi recurrence coefficients"""
    if n == 0:
        return 0.5 * (a + b) + 1.0, 0.5 * (a - b), 0.0
    an = (2*n+1+a+b)*(2*n+2+a+b) / (2*(n+1)*(n+1+a+b))
    bn = (a+b)*(a-b)*(2*n+1+a+b) / (2*(n+1)*(n+1+a+b)*(2*n+a+b))
    cn = (n+a)*(n+b)*(2*n+2+a+b) / ((n+1)*(n+1+a+b)*(2*n+a+b))
    return an, bn, cn


def integrated_jrc(a, b, n):
    """Integrated Jacobi recurrence coefficients"""
    if n == 0:
        an = bn = -0.5
        cn = 0.0
    elif n == 1:
        an = (a + b + 2) / 2
        bn = (a - 3*b - 2) / 2
        cn = 0.0
    else:
        an, bn, cn = jrc(a-1, b+1, n-1)
    return an, bn, cn


def dubiner_weights(axis: int, degree_shift: int, variant: str | None) -> tuple[int, int]:
    """Return the Jacobi weights for the shifted Dubiner recurrence.

    Parameters
    ----------
    axis : int
        Zero-based coordinate index.
    degree_shift : int
        Total degree on the preceding axes.
    variant : str or None
        Expansion variant.

    Returns
    -------
    tuple[int, int]
        Jacobi exponents (alpha, beta).
    """
    if variant == "bubble":
        return 2 * degree_shift, 0
    elif variant == "dual":
        return 2 * degree_shift + 2 * axis + 1, 1
    else:
        return 2 * degree_shift + axis, 0


def dubiner_norm2(axis: int, degree_shift: int, i: int, variant: str | None) -> float:
    """Return the squared normalization of a shifted Dubiner mode.

    Parameters
    ----------
    axis : int
        Zero-based coordinate index.
    degree_shift : int
        Total degree on the preceding axes.
    i : int
        Mode index on this axis.
    variant : str or None
        Expansion variant.

    Returns
    -------
    float
        Squared scale of the Jacobi factor.
    """
    d = axis + 1
    if variant is None:
        return (2 * (degree_shift + i) + d) / d
    shift = 1 if variant == "dual" else 0
    p = i + shift
    alpha = 2 * (degree_shift + d * shift) - 1
    norm2 = (0.5 + d) / d
    if p > 0 and p + alpha > 0:
        norm2 *= (p + alpha) * (2*p + alpha) / p
    return norm2


def pad_coordinates(ref_pts, embedded_dim):
    """Pad reference coordinates by appending -1.0."""
    return tuple(ref_pts) + (-1.0, )*(embedded_dim - len(ref_pts))


def pad_jacobian(A, embedded_dim):
    """Pad coordinate mapping Jacobian by appending zero rows."""
    A = numpy.pad(A, [(0, embedded_dim - A.shape[0]), (0, 0)])
    return tuple(row[..., None] for row in A)


def jacobi_factors(x, y, z, dx, dy, dz):
    fb = 0.5 * (y + z)
    fa = x + (fb + 1.0)
    fc = fb ** 2
    dfa = dfb = dfc = None
    if dx is not None:
        dfb = 0.5 * (dy + dz)
        dfa = dx + dfb
        dfc = 2 * fb * dfb
    return fa, fb, fc, dfa, dfb, dfc


def _product_derivative(factor: numpy.ndarray,
                        dfactor: numpy.ndarray | None,
                        ddfactor: numpy.ndarray | None,
                        operands: list[numpy.ndarray],
                        order: int) -> numpy.ndarray:
    """Differentiate a recurrence factor times a basis derivative tensor.

    Parameters
    ----------
    factor : numpy.ndarray
        The recurrence factor.
    dfactor : numpy.ndarray, optional
        The first derivative of the recurrence factor.
    ddfactor : numpy.ndarray, optional
        The second derivative of the recurrence factor.
    operands : list[numpy.ndarray]
        List of basis derivative tensors up to order rank.
    order : int
        The derivative order of the output.

    Returns
    -------
    numpy.ndarray
        The differentiated product tensor of shape (len(mis(dim, rank)), num_points).

    """
    from FIAT.polynomial_set import mis

    dim = dfactor.shape[0] if dfactor is not None else 0
    alphas = mis(dim, order)

    # result = F * D^alpha G
    result = factor * operands[order]
    dtype = result.dtype

    if dfactor is not None and order >= 1:
        alpha_minus1 = mis(dim, order - 1)
        idx_of_minus1 = {alpha: j for j, alpha in enumerate(alpha_minus1)}
        DF = numpy.zeros((len(alphas), len(alpha_minus1), *dfactor.shape[1:]), dtype=dtype)
        for i, alpha in enumerate(alphas):
            for d in range(dim):
                if alpha[d] < 1:
                    continue
                alpha_minus = list(alpha)
                alpha_minus[d] -= 1
                j = idx_of_minus1[tuple(alpha_minus)]
                DF[i, j] += alpha[d] * dfactor[d]
        # result += alpha * D F * D^(alpha-1) G
        result += numpy.einsum("ij...,j...->i...", DF, operands[order-1])

    if ddfactor is not None and order >= 2:
        alpha_minus2 = mis(dim, order - 2)
        idx_of_minus2 = {alpha: j for j, alpha in enumerate(alpha_minus2)}
        DDF = numpy.zeros((len(alphas), len(alpha_minus2), *ddfactor.shape[2:]), dtype=dtype)
        for i, alpha in enumerate(alphas):
            for d1 in range(dim):
                for d2 in range(d1, dim):
                    if alpha[d1] < 1 + (d1 == d2) or alpha[d2] < 1 + (d1 == d2):
                        continue
                    alpha_minus = list(alpha)
                    alpha_minus[d1] -= 1
                    alpha_minus[d2] -= 1
                    j = idx_of_minus2[tuple(alpha_minus)]
                    if d1 == d2:
                        a2 = alpha[d1] * (alpha[d1] - 1) // 2
                    else:
                        a2 = alpha[d1] * alpha[d2]
                    DDF[i, j] += a2 * ddfactor[d1, d2]
        # result += alpha*(alpha-1) * D^2 F * D^(alpha-2) G
        result += numpy.einsum("ij...,j...->i...", DDF, operands[order-2])

    return result


def dubiner_recurrence(dim: int,
                       n: int,
                       order: int,
                       ref_pts: numpy.ndarray,
                       Jinv: numpy.ndarray,
                       scale: float,
                       variant: str | None = None,
                       *, axis_shift: int = 0, degree_shift: int = 0) -> list[numpy.ndarray]:
    """Tabulate a Dubiner expansion set using the recurrence from (Kirby 2010).

    Parameters
    ----------
    dim : int
        The spatial dimension of the simplex.
    n : int
        The polynomial degree.
    order : int
        The maximum order of differentiation.
    ref_pts : numpy.ndarray
        An ``ndarray`` with the coordinates on the default (-1, 1)^d simplex.
    Jinv : numpy.ndarray
        The inverse of the Jacobian of the coordinate mapping from the default simplex.
    scale : float
        A scale factor that sets the first member of expansion set.
    variant : str, optional
        Choose between the default (None) orthogonal basis,
        'bubble' for integrated Jacobi polynomials,
        or 'dual' for the L2-duals of the integrated Jacobi polynomials.
    axis_shift : int, optional
        The first collapsed axis to tabulate.
    degree_shift : int, optional
        The total degree on the preceding axes.

    Returns
    -------
    list[numpy.ndarray]
        A list of numpy arrays with tabulations of the expansion set and its derivatives.

    """
    if variant not in [None, "bubble", "dual"]:
        raise ValueError(f"Invalid variant {variant}")
    if variant == "bubble" and axis_shift == 0:
        scale = -scale

    num_members = math.comb(n + dim, dim)

    pad_dim = dim + 2
    dX = pad_jacobian(Jinv, pad_dim)

    phi0 = numpy.array([sum((ref_pts[i] - ref_pts[i] for i in range(dim)), 0.0)])
    dtype = phi0.dtype
    results = [
        numpy.zeros((num_members, math.comb(dim+k-1, k), *phi0.shape[1:]), dtype=dtype)
        for k in range(order+1)
    ]

    phi = results[0]
    phi[0] = scale
    if dim == 0 or n == 0:
        phi[0] *= math.sqrt(math.prod(dubiner_norm2(axis, degree_shift, 0, variant)
                                      for axis in range(axis_shift, axis_shift + dim)))
        return results
    if dim > 3 or dim < 0:
        raise ValueError("Invalid number of spatial dimensions")

    coefficients = integrated_jrc if variant == "bubble" else jrc
    X = pad_coordinates(ref_pts, pad_dim)
    idx = (lambda p: p, morton_index2, morton_index3)[dim-1]
    for codim in range(dim):
        # Extend the basis from codim to codim + 1
        axis = axis_shift + codim
        fa, fb, fc, dfa, dfb, dfc = jacobi_factors(*X[codim:codim+3], *dX[codim:codim+3])
        ddfc = 2 * numpy.outer(dfb, dfb)
        for sub_index in reference_element.lattice_iter(0, n, codim):
            # handle i = 0
            icur = idx(*sub_index, 0)
            inext = idx(*sub_index, 1)

            alpha, beta = dubiner_weights(axis, degree_shift + sum(sub_index), variant)
            a, b, _ = coefficients(alpha, beta, 0)

            fcur = a * fa - b * fb
            phi[inext] = phi[icur] * fcur
            if order:
                dfcur = a * dfa - b * dfb
                cur = [result[icur] for result in results]
                deg = sum(sub_index) + 1
                for k in range(1, min(order, deg)+1):
                    results[k][inext] = _product_derivative(fcur, dfcur, None, cur, k)

            # general i by recurrence
            for i in range(1, n - sum(sub_index)):
                iprev, icur, inext = icur, inext, idx(*sub_index, i + 1)
                a, b, c = coefficients(alpha, beta, i)

                fcur = a * fa - b * fb
                fprev = -c * fc
                phi[inext] = phi[icur] * fcur
                phi[inext] += phi[iprev] * fprev

                dfcur = a * dfa - b * dfb
                dfprev = -c * dfc
                ddfprev = -c * ddfc

                cur = [result[icur] for result in results]
                prev = [result[iprev] for result in results]
                deg = sum(sub_index) + 1 + i
                for k in range(1, min(order, deg)+1):
                    results[k][inext] = _product_derivative(fcur, dfcur, None, cur, k)
                    results[k][inext] += _product_derivative(fprev, dfprev, ddfprev, prev, k)

        # normalize
        for index in reference_element.lattice_iter(0, n+1, codim + 1):
            icur = idx(*index)
            scale = math.sqrt(dubiner_norm2(axis, degree_shift + sum(index[:-1]), index[-1], variant))
            for result in results:
                result[icur] *= scale
    return results


def C0_basis(top, n, tabulations):
    """Modify a tabulation of an expansion set to enforce C0-continuity.

    :arg top: The topology of the simplex.
    :arg n: The polynomial degree.
    :arg tabulations: An iterable of tabulations of the expansion set in
        lexicographical order.

    :returns: A tuple of tabulations of the C0 basis in hierarchical order.
    """
    dim = max(top)
    idx = (lambda p: p, morton_index2, morton_index3)[dim-1]
    # Recover facet bubbles
    for phi in tabulations:
        icur = 0
        phi[icur] *= -1.0
        for inext in range(1, dim+1):
            phi[icur] -= phi[inext]
        if dim == 2:
            for i in range(2, n+1):
                phi[idx(0, i)] -= phi[idx(1, i-1)]
        elif dim == 3:
            for i in range(2, n+1):
                for j in range(0, n+1-i):
                    phi[idx(0, i, j)] -= phi[idx(1, i-1, j)]
                icur = idx(0, 0, i)
                phi[icur] -= phi[idx(0, 1, i-1)]
                phi[icur] -= phi[idx(1, 0, i-1)]

    # Order the basis by entity, and hierarchically by degree on each entity.
    # Number the vertex functions first
    dofs = list(top[0])
    for entity_dim in range(1, min(dim, n-1) + 1):
        # Barycentric multi-indices of the entity bubbles added at each degree
        betas = [(1, *beta) for k in range(entity_dim+1, n+1)
                 for beta in reference_element.multiindex_equal(entity_dim, k-1, imin=1)]
        for entity in sorted(top[entity_dim]):
            verts = list(top[entity_dim][entity])
            for beta in betas:
                alpha = numpy.zeros(dim+1, dtype=int)
                alpha[verts] = beta
                # The hierarchical index has no component for vertex 0,
                # so the next vertex takes its exponent
                alpha[verts[1]] += alpha[0]
                dofs.append(idx(*alpha[1:]))

    return tuple(phi[dofs] for phi in tabulations)


def xi_triangle(eta):
    """Maps from [-1,1]^2 to the (-1,1) reference triangle."""
    eta1, eta2 = eta
    xi1 = 0.5 * (1.0 + eta1) * (1.0 - eta2) - 1.0
    xi2 = eta2
    return (xi1, xi2)


def xi_tetrahedron(eta):
    """Maps from [-1,1]^3 to the -1/1 reference tetrahedron."""
    eta1, eta2, eta3 = eta
    xi1 = 0.25 * (1. + eta1) * (1. - eta2) * (1. - eta3) - 1.
    xi2 = 0.5 * (1. + eta2) * (1. - eta3) - 1.
    xi3 = eta3
    return xi1, xi2, xi3


class ExpansionSet(object):
    def __new__(cls, *args, **kwargs):
        """Returns an ExpansionSet instance appropriate for the given
        reference element."""
        if cls is not ExpansionSet:
            return super().__new__(cls)
        try:
            ref_el = args[0]
            expansion_set = {
                reference_element.POINT: PointExpansionSet,
                reference_element.LINE: LineExpansionSet,
                reference_element.TRIANGLE: TriangleExpansionSet,
                reference_element.TETRAHEDRON: TetrahedronExpansionSet,
            }[ref_el.get_shape()]
            return expansion_set(*args, **kwargs)
        except KeyError:
            raise ValueError("Invalid reference element type.")

    def __init__(self, ref_el, scale=None, variant=None):
        self.ref_el = ref_el
        sd = ref_el.get_spatial_dimension()
        top = ref_el.get_topology()
        # Map the UFC simplex onto [-1, 1]
        self.base_ref_el = reference_element.default_simplex(sd)
        base_verts = self.base_ref_el.get_vertices()

        self.affine_mappings = [reference_element.make_affine_mapping(
                                ref_el.get_vertices_of_subcomplex(top[sd][cell]),
                                base_verts) for cell in top[sd]]
        if scale is None:
            scale = math.sqrt(1.0 / self.base_ref_el.volume())
        self.scale = scale
        self.variant = variant
        self.continuity = "C0" if variant == "bubble" else None
        self.recurrence_order = math.inf
        self._dmats_cache = {}
        self._cell_node_map_cache = {}

    def reconstruct(self, ref_el=None, scale=None, variant=None):
        """Reconstructs this ExpansionSet with modified arguments."""
        return ExpansionSet(ref_el or self.ref_el,
                            scale=scale or self.scale,
                            variant=variant or self.variant)

    def get_scale(self, cell=0):
        scale = self.scale
        sd = self.ref_el.get_spatial_dimension()
        if isinstance(scale, str):
            vol = self.ref_el.volume_of_subcomplex(sd, cell)
            scale = scale.lower()
            if scale == "orthonormal":
                scale = math.sqrt(1.0 / vol)
            elif scale == "l2 piola":
                scale = 1.0 / vol
        if self.variant in ("bubble", "dual"):
            numerator = 2**sd if self.variant == "bubble" else (-1)**sd
            scale *= numerator / math.sqrt(math.prod(range(3, 2*sd + 2, 2)))
        return scale

    def get_num_members(self, n):
        return polynomial_dimension(self.ref_el, n, self.continuity)

    def get_cell_node_map(self, n):
        try:
            return self._cell_node_map_cache[n]
        except KeyError:
            cell_node_map = polynomial_cell_node_map(self.ref_el, n, self.continuity)
            return self._cell_node_map_cache.setdefault(n, cell_node_map)

    def _tabulate_on_cell(self, n, pts, order=0, cell=0, direction=None):
        """Returns a dict of tabulations such that
        tabulations[alpha][i, j] = D^alpha phi_i(pts[j])."""
        from FIAT.polynomial_set import mis
        lorder = min(order, self.recurrence_order)
        A, b = self.affine_mappings[cell]
        ref_pts = numpy.add(numpy.dot(pts, A.T), b).T
        Jinv = A if direction is None else numpy.dot(A, direction)[:, None]
        sd = self.ref_el.get_spatial_dimension()
        scale = self.get_scale(cell=cell)
        phi = dubiner_recurrence(sd, n, lorder, ref_pts, Jinv,
                                 scale, variant=self.variant)
        if self.continuity == "C0":
            phi = C0_basis(self.base_ref_el.get_topology(), n, phi)

        # Pack linearly independent components into a dictionary
        result = {}
        for r in range(len(phi)):
            vr = numpy.asarray(phi[r])
            vr = vr.transpose(1, 0, *range(2, vr.ndim))
            for j, alpha in enumerate(mis(sd, r)):
                result[alpha] = vr[j]

        def distance(alpha, beta):
            return sum(ai != bi for ai, bi in zip(alpha, beta))

        # Use dmats only for derivatives above the configured recurrence order.
        for i in range(len(phi), order + 1):
            dmats = self.get_dmats(n, cell=cell)
            for alpha in mis(sd, i):
                base_alpha = next(a for a in result if sum(a) == i-1 and distance(alpha, a) == 1)
                vals = result[base_alpha]
                for dmat, start, end in zip(dmats, base_alpha, alpha):
                    for j in range(start, end):
                        vals = numpy.dot(dmat.T, vals)
                result[alpha] = vals
        return result

    def _tabulate(self, n, pts, order=0):
        """A version of tabulate() that also works for a single point."""
        pts = numpy.asarray(pts)
        unique = self.continuity is not None and order == 0
        cell_point_map = compute_cell_point_map(self.ref_el, pts, unique=unique)
        phis = {cell: self._tabulate_on_cell(n, pts[ipts], order, cell=cell)
                for cell, ipts in cell_point_map.items()}

        if not self.ref_el.is_macrocell():
            return phis[0]

        if pts.dtype == object:
            # If binning is undefined, scale by the characteristic function of each subcell
            tol = calibrate_tolerance(1E-12, numpy.array(self.ref_el.vertices).dtype)
            Xi = compute_partition_of_unity(self.ref_el, pts, unique=unique, tol=tol)
            for cell, phi in phis.items():
                for alpha in phi:
                    phi[alpha] *= Xi[cell]
        elif not unique:
            # If binning is not unique, divide by the multiplicity of each point
            mult = numpy.zeros(pts.shape[:-1])
            for cell, ipts in cell_point_map.items():
                mult[ipts] += 1
            for cell, ipts in cell_point_map.items():
                phi = phis[cell]
                for alpha in phi:
                    phi[alpha] /= mult[None, ipts]

        # Insert subcell tabulations into the corresponding submatrices
        idx = lambda *args: args if args[-1] is Ellipsis else numpy.ix_(*args)
        num_phis = self.get_num_members(n)
        cell_node_map = self.get_cell_node_map(n)
        result = {}
        base_phi = tuple(phis.values())[0]
        for alpha in base_phi:
            dtype = base_phi[alpha].dtype
            result[alpha] = numpy.zeros((num_phis, *pts.shape[:-1]), dtype=dtype)
            for cell in cell_point_map:
                ibfs = cell_node_map[cell]
                ipts = cell_point_map[cell]
                result[alpha][idx(ibfs, ipts)] += phis[cell][alpha]
        return result

    def tabulate_normal_jumps(self, n, ref_pts, facet, order=0):
        """Tabulates the normal derivative jumps on reference points on a facet.

        :arg n: the polynomial degree.
        :arg ref_pts: an iterable of points on the reference facet.
        :arg facet: the facet id.
        :kwarg order: the order of differentiation.

        :returns: a numpy array of tabulations of normal derivative jumps.
        """
        sd = self.ref_el.get_spatial_dimension()
        transform = self.ref_el.get_entity_transform(sd-1, facet)
        pts = transform(ref_pts)
        cell_point_map = compute_cell_point_map(self.ref_el, pts, unique=False)
        cell_node_map = self.get_cell_node_map(n)

        num_phis = self.get_num_members(n)
        results = numpy.zeros((order+1, num_phis, *pts.shape[:-1]))

        for cell in cell_point_map:
            ipts = cell_point_map[cell]
            ibfs = cell_node_map[cell]
            normal = self.ref_el.compute_normal(facet, cell=cell)
            side = numpy.dot(normal, self.ref_el.compute_normal(facet))
            phi = self._tabulate_on_cell(n, pts[ipts], order, cell=cell)
            v0 = phi[(0,)*sd]
            for r in range(order+1):
                vr = numpy.zeros((sd,)*r + v0.shape, dtype=v0.dtype)
                for index in numpy.ndindex(vr.shape[:r]):
                    vr[index] = phi[tuple(map(index.count, range(sd)))]
                for _ in range(r):
                    vr = numpy.tensordot(normal, vr, axes=(0, 0))

                indices = numpy.ix_(ibfs, ipts)
                if r % 2 == 0 and side < 0:
                    results[r][indices] -= vr
                else:
                    results[r][indices] += vr
        return results

    def tabulate_jumps(self, n, points, order=0):
        """Tabulates derivative jumps on given points.

        :arg n: the polynomial degree.
        :arg points: an iterable of points on the cell complex.
        :kwarg order: the order of differentiation.

        :returns: a dictionary of tabulations of derivative jumps across interior facets.
        """

        from FIAT.polynomial_set import mis
        sd = self.ref_el.get_spatial_dimension()
        num_members = self.get_num_members(n)
        cell_node_map = self.get_cell_node_map(n)
        cell_point_map = compute_cell_point_map(self.ref_el, points, unique=False)

        num_jumps = 0
        facet_point_map = {}
        for facet in self.ref_el.get_interior_facets(sd-1):
            try:
                cells = self.ref_el.connectivity[(sd-1, sd)][facet]
                ipts = list(set.intersection(*(set(cell_point_map[c]) for c in cells)))
                if ipts != ():
                    facet_point_map[facet] = ipts
                    num_jumps += len(ipts)
            except KeyError:
                pass

        derivs = {cell: self._tabulate_on_cell(n, points, order=order, cell=cell)
                  for cell in cell_point_map}

        jumps = {}
        for r in range(order+1):
            cur = 0
            alphas = mis(sd, r)
            jumps[r] = numpy.zeros((num_members, len(alphas) * num_jumps))
            for facet, ipts in facet_point_map.items():
                c0, c1 = self.ref_el.connectivity[(sd-1, sd)][facet]
                for alpha in alphas:
                    ijump = range(cur, cur + len(ipts))
                    jumps[r][numpy.ix_(cell_node_map[c1], ijump)] += derivs[c1][alpha][:, ipts]
                    jumps[r][numpy.ix_(cell_node_map[c0], ijump)] -= derivs[c0][alpha][:, ipts]
                    cur += len(ipts)
        return jumps

    def get_embedding(self, degree: int, embedded_degree: int) -> list[int]:
        """Return the indices of the modes of one degree in a higher-degree expansion.

        Parameters
        ----------
        degree : int
            Degree of the source expansion.
        embedded_degree : int
            Degree of the target expansion.

        Returns
        -------
        list[int]
            Index of each source mode in the target expansion.
        """
        if degree < (1 if self.continuity == "C0" else 0):
            raise NotImplementedError(f"The expansion has no basis of degree {degree}")
        source = polynomial_entity_ids(self.ref_el, degree, self.continuity)
        target = polynomial_entity_ids(self.ref_el, embedded_degree, self.continuity)
        # The modes on each entity are hierarchical by degree.
        return [j for dim in source for entity, modes in source[dim].items()
                for j in target[dim][entity][:len(modes)]]

    def get_xmats(self, degree: int, cell: int = 0) -> numpy.ndarray:
        """Return the matrices of multiplication by each coordinate.

        Parameters
        ----------
        degree : int
            Degree of the input expansion.
        cell : int
            Index of the simplex in the reference complex.

        Returns
        -------
        numpy.ndarray
            X such that x_i phi_k = sum_j X[i, j, k] phi_j, with phi_j in P_{degree+1}.
        """
        if self.variant is not None:
            raise NotImplementedError("Coordinate multiplication requires the orthogonal expansion")
        dim = self.ref_el.get_spatial_dimension()
        X = _dubiner_xmats(dim, degree+1)[:, :, :polynomial_dimension(self.base_ref_el, degree)]
        # Map UFC coordinates to the vertices of this simplex.
        top = self.ref_el.get_topology()
        verts = self.ref_el.get_vertices_of_subcomplex(top[dim][cell])
        A, b = reference_element.make_affine_mapping(reference_element.ufc_simplex(dim).get_vertices(), verts)
        return numpy.tensordot(A, X, axes=1) + numpy.multiply.outer(b, numpy.eye(*X.shape[1:]))

    def get_dmats(self, degree, cell=0):
        """Return D such that d/dx_i phi_k = sum_j D[i, j, k] phi_j."""
        key = (degree, cell)
        cache = self._dmats_cache
        try:
            return cache[key]
        except KeyError:
            pass
        if degree == 0:
            return cache.setdefault(key, numpy.zeros((self.ref_el.get_spatial_dimension(), 1, 1), "d"))

        # Map the gradient from the UFC simplex to this simplex.
        dim = self.ref_el.get_spatial_dimension()
        top = self.ref_el.get_topology()
        verts = self.ref_el.get_vertices_of_subcomplex(top[dim][cell])
        A, _ = reference_element.make_affine_mapping(verts, reference_element.ufc_simplex(dim).get_vertices())
        D = numpy.tensordot(A.T, _dubiner_dmats(dim, degree), axes=1)
        if self.variant is not None:
            # Change from the orthogonal basis to this basis.
            V = _dubiner_variant_coefficients(dim, degree, self.variant)
            if self.continuity == "C0":
                V = C0_basis(self.base_ref_el.get_topology(), degree, (V.T,))[0].T
            D = numpy.linalg.solve(V, D @ V)
        return cache.setdefault(key, D)

    def tabulate(self, n, pts):
        if len(pts) == 0:
            return numpy.array([])
        sd = self.ref_el.get_spatial_dimension()
        return self._tabulate(n, pts)[(0,) * sd]

    def tabulate_derivatives(self, n, pts):
        from FIAT.polynomial_set import mis
        vals = self._tabulate(n, pts, order=1)
        # Create the ordinary data structure.
        sd = self.ref_el.get_spatial_dimension()
        v = vals[(0,) * sd]
        dv = [vals[alpha] for alpha in mis(sd, 1)]
        data = [[(v[i, j], [vi[i, j] for vi in dv])
                 for j in range(v.shape[1])]
                for i in range(v.shape[0])]
        return data

    def tabulate_jet(self, n, pts, order=1):
        vals = self._tabulate(n, pts, order=order)
        # Create the ordinary data structure.
        sd = self.ref_el.get_spatial_dimension()
        v0 = vals[(0,) * sd]
        data = [v0]
        for r in range(1, order+1):
            vr = numpy.zeros((sd,) * r + v0.shape, dtype=v0.dtype)
            for index in numpy.ndindex(vr.shape[:r]):
                vr[index] = vals[tuple(map(index.count, range(sd)))]
            data.append(vr.transpose((r, r+1) + tuple(range(r))))
        return data

    def __eq__(self, other):
        return (type(self) is type(other) and
                self.ref_el == other.ref_el and
                self.variant == other.variant and
                self.continuity == other.continuity)


class DubinerAxisExpansionSet(ExpansionSet):
    r"""The factors of the Dubiner expansion on one axis.

    On the unit interval, member :math:`i` is the normalized Jacobi
    polynomial :math:`h_i(\eta)`. Its weights depend on the axis
    and the total degree of the preceding axes in the simplex. The
    first axis carries the overall scale and sign of the expansion.
    The member is singular in Cartesian coordinates at the collapsed
    vertex, but its product with the powers of :math:`1-\eta` on the
    later axes is a polynomial.

    Parameters
    ----------
    ref_el : Simplex
        Reference interval.
    axis_shift : int
        Zero-based axis in the collapsed coordinates.
    degree_shift : int
        Total degree on earlier axes.
    variant : str, optional
        The default (None) orthogonal basis, ``"bubble"`` for integrated Jacobi
        polynomials, or ``"dual"`` for their L2-duals.
    scale : float, optional
        Multiplier for every member.
    """

    def __init__(self, ref_el: reference_element.Simplex, axis_shift: int, degree_shift: int,
                 variant: str | None = None, scale: float = 1.0) -> None:
        if ref_el.get_spatial_dimension() != 1:
            raise ValueError("DubinerAxisExpansionSet requires a one-dimensional cell")
        super().__init__(ref_el, variant=variant, scale=scale)
        self.axis_shift = axis_shift
        self.degree_shift = degree_shift
        self.continuity = None

    def __eq__(self, other: object) -> bool:
        return (super().__eq__(other) and self.axis_shift == other.axis_shift and self.scale == other.scale
                and self.degree_shift == other.degree_shift and self.variant == other.variant)

    def reconstruct(self, ref_el: reference_element.Simplex | None = None, scale: float | None = None,
                    variant: str | None = None) -> "DubinerAxisExpansionSet":
        """Return a copy with the given parameters replaced.

        Parameters
        ----------
        ref_el : Simplex, optional
            Reference interval.
        scale : float, optional
            Multiplier for the basis.
        variant : str, optional
            The Jacobi variant.

        Returns
        -------
        DubinerAxisExpansionSet
            The expansion set with the same axis and preceding degree.
        """
        return type(self)(self.ref_el if ref_el is None else ref_el, self.axis_shift, self.degree_shift,
                          self.variant if variant is None else variant, self.scale if scale is None else scale)

    def get_xmats(self, degree: int, cell: int = 0) -> numpy.ndarray:
        """Reject coordinate multiplication in this basis."""
        raise NotImplementedError("Coordinate multiplication requires the orthogonal expansion on a simplex")

    def get_dmats(self, degree: int, cell: int = 0) -> numpy.ndarray:
        """Reject derivative matrices in this basis."""
        raise NotImplementedError("Derivative matrices require the expansion on a simplex")

    def _tabulate_on_cell(self, n: int, pts: numpy.ndarray, order: int = 0, cell: int = 0,
                          direction: numpy.ndarray | None = None) -> dict[tuple[int, ...], numpy.ndarray]:
        A, b = self.affine_mappings[cell]
        ref_pts = (pts @ A.T + b).T
        Jinv = A if direction is None else (A @ direction)[:, None]
        jet = dubiner_recurrence(1, n, order, ref_pts, Jinv, self.scale, self.variant,
                                 axis_shift=self.axis_shift, degree_shift=self.degree_shift)
        return {(r,): hr[:, 0] for r, hr in enumerate(jet)}


class DuffyExpansionSet(ExpansionSet):
    r"""An expansion set whose members factor on collapsed coordinates.

    The collapsed coordinates :math:`\eta \in [0, 1]^d` map to the point
    with barycentric coordinates

    .. math:: \lambda_{q+1} = \eta_q \prod_{u > q} (1 - \eta_u).

    On a tensor-product grid of collapsed coordinates, the lattice polynomials
    :math:`\phi` are products of one-dimensional factors.  The members of the expansion set are
    :math:`M \phi` with the sparse matrix :math:`M` from
    :meth:`get_duffy_map`.  This class implements the Dubiner basis.
    """

    def get_duffy_map(self, n):
        r"""Return the matrix :math:`M` that maps the lattice polynomials :math:`\phi` to the members :math:`M \phi`.

        Parameters
        ----------
        n : int
            The polynomial degree.

        Returns
        -------
        scipy.sparse.csr_array
            The matrix with a row for each member of the expansion set and a
            column for each lattice polynomial, in lexicographic order of the
            lattice multi-index :math:`(i_0, \dots, i_{d-1})`.
        """
        sd = self.ref_el.get_spatial_dimension()
        idx = (lambda p: p, morton_index2, morton_index3)[sd-1]
        # Reverse each tuple from lattice_iter to enumerate the lattice in lexicographic order.
        rows = [idx(*reversed(p)) for p in reference_element.lattice_iter(0, n + 1, sd)]
        M = scipy.sparse.csr_array((numpy.ones(len(rows)), (rows, range(len(rows)))))
        if self.continuity == "C0":
            # Apply the same row operations as for a tabulation of the members.
            M, = C0_basis(self.base_ref_el.get_topology(), n, [M.tolil()])
            M = M.tocsr()
        return M


class PointExpansionSet(ExpansionSet):
    """Evaluates the point basis on a point reference element."""
    def __init__(self, ref_el, **kwargs):
        if ref_el.get_spatial_dimension() != 0:
            raise ValueError("Must have a point")
        super().__init__(ref_el, **kwargs)

    def _tabulate_on_cell(self, n, pts, order=0, cell=0, direction=None):
        """Returns a dict of tabulations such that
        tabulations[alpha][i, j] = D^alpha phi_i(pts[j])."""
        assert n == 0 and order == 0
        return {(): numpy.ones((1, len(pts)))}


class LineExpansionSet(DuffyExpansionSet):
    """Evaluates the Legendre basis on a line reference element."""
    def __init__(self, ref_el, **kwargs):
        if ref_el.get_spatial_dimension() != 1:
            raise Exception("Must have a line")
        super().__init__(ref_el, **kwargs)

    def _tabulate_on_cell(self, n, pts, order=0, cell=0, direction=None):
        """Returns a dict of tabulations such that
        tabulations[alpha][i, j] = D^alpha phi_i(pts[j])."""
        if self.variant is not None:
            return super()._tabulate_on_cell(n, pts, order=order, cell=cell, direction=direction)

        A, b = self.affine_mappings[cell]
        Jinv = A[0, 0] if direction is None else numpy.dot(A, direction)
        xs = numpy.add(numpy.dot(pts, A.T), b)
        results = {}
        scale = self.get_scale(cell=cell) * numpy.sqrt(2 * numpy.arange(n+1) + 1)
        for k in range(order+1):
            v = numpy.zeros((n + 1, *xs.shape[:-1]), xs.dtype)
            if n >= k:
                v[k:] = jacobi.eval_jacobi_batch(k, k, n-k, xs)
            for p in range(n + 1):
                v[p] *= scale[p]
                scale[p] *= 0.5 * (p + k + 1) * Jinv
            results[(k,)] = v
        return results


class HypercubeExpansionSet(ExpansionSet):
    """Products of shifted Legendre polynomials of bounded total degree."""

    def __init__(self, ref_el: reference_element.Cell) -> None:
        if not reference_element.is_hypercube(ref_el) or ref_el.is_macrocell():
            raise ValueError("Legendre products require a hypercube")
        self.ref_el = reference_element.flatten_reference_cube(ref_el)
        self.continuity = None
        vertices = numpy.asarray(self.ref_el.get_vertices())
        # Map the reference box to [-1, 1]^d.
        A = numpy.diag(2 / (vertices[-1] - vertices[0]))
        self.affine_mappings = [(A, -1 - A @ vertices[0])]
        self.scale = 1.0
        self.variant = None

    def reconstruct(self, ref_el: reference_element.Cell | None = None, scale: float | str | None = None,
                    variant: str | None = None) -> "HypercubeExpansionSet":
        """Reconstruct the Legendre products on a reference hypercube."""
        if scale not in (None, 1) or variant is not None:
            raise NotImplementedError("Legendre products support only unit scaling and the default variant")
        return type(self)(ref_el or self.ref_el)

    def _tabulate_on_cell(self, n: int, pts: numpy.ndarray, order: int = 0,
                          cell: int = 0, direction: numpy.ndarray | None = None) -> dict:
        """Tabulate products of univariate Legendre derivatives."""
        if direction is not None:
            raise NotImplementedError("Directional derivatives of Legendre products are not implemented")
        dim = self.ref_el.get_spatial_dimension()
        shape = numpy.shape(pts)[:-1]
        A, b = self.affine_mappings[cell]
        x = numpy.reshape(pts, (-1, dim)) @ A.T + b
        degrees = numpy.array(self._indices(n)).T
        values = [[A[i, i]**k * jacobi.eval_jacobi_deriv_batch(0, 0, n, x[:, i:i+1], k)
                   for k in range(order + 1)] for i in range(dim)]
        result = {}
        for r in range(order + 1):
            for alpha in reference_element.multiindex_equal(dim, r):
                factors = [values[i][k][degrees[i]] for i, k in enumerate(alpha)]
                result[alpha] = numpy.prod(factors, axis=0).reshape((degrees.shape[1], *shape))
        return result

    def get_cell_node_map(self, n: int) -> numpy.ndarray:
        """Return the expansion indices on the single reference cell."""
        return numpy.arange(self.get_num_members(n))[None, :]

    def _indices(self, degree: int) -> list[tuple[int, ...]]:
        """Enumerate the multi-indices of the Legendre products.

        Parameters
        ----------
        degree : int
            Maximum total degree.

        Returns
        -------
        list[tuple[int, ...]]
            Multi-indices in expansion order.
        """
        dim = self.ref_el.get_spatial_dimension()
        return [a for r in range(degree + 1) for a in reference_element.multiindex_equal(dim, r)]

    def get_xmats(self, degree: int, cell: int = 0) -> numpy.ndarray:
        """Return coordinate multiplication for shifted Legendre products.

        Parameters
        ----------
        degree : int
            Degree of the input expansion.
        cell : int
            Reference cell index.

        Returns
        -------
        numpy.ndarray
            Matrices with one column per input mode and one row per mode
            of the expansion of degree one higher.
        """
        if degree < 0:
            raise ValueError("Coordinate multiplication requires a nonnegative degree")
        A, b = self.affine_mappings[cell]
        modes = self._indices(degree+1)
        positions = {alpha: j for j, alpha in enumerate(modes)}
        size = self.get_num_members(degree)
        X = numpy.zeros((len(A), len(modes), size))
        # Use (2n+1) t P_n = (n+1) P_{n+1} + n P_{n-1} with t = A_ii x_i + b_i.
        for col, alpha in enumerate(modes[:size]):
            for i, n in enumerate(alpha):
                beta = list(alpha)
                X[i, col, col] = -b[i] / A[i, i]
                scale = 1 / ((2*n+1) * A[i, i])
                beta[i] = n+1
                X[i, positions[tuple(beta)], col] = (n+1) * scale
                if n:
                    beta[i] = n-1
                    X[i, positions[tuple(beta)], col] = n * scale
        return X

    def get_dmats(self, degree: int, cell: int = 0) -> numpy.ndarray:
        """Return the derivative matrices of the Legendre products."""
        dim = self.ref_el.get_spatial_dimension()
        A, _ = self.affine_mappings[cell]
        degrees = self._indices(degree)
        positions = {a: j for j, a in enumerate(degrees)}
        dmats = numpy.zeros((dim, len(degrees), len(degrees)))
        # Use P_n' = sum_{j=n-1,n-3,...} (2j+1) P_j.
        for col, alpha in enumerate(degrees):
            for i, n in enumerate(alpha):
                beta = list(alpha)
                for j in range(n - 1, -1, -2):
                    beta[i] = j
                    dmats[i, positions[tuple(beta)], col] = A[i, i] * (2*j + 1)
        return dmats


class TriangleExpansionSet(DuffyExpansionSet):
    """Evaluates the orthonormal Dubiner basis on a triangular
    reference element."""
    def __init__(self, ref_el, **kwargs):
        if ref_el.get_spatial_dimension() != 2:
            raise Exception("Must have a triangle")
        super().__init__(ref_el, **kwargs)


class TetrahedronExpansionSet(DuffyExpansionSet):
    """Collapsed orthonormal polynomial expansion on a tetrahedron."""
    def __init__(self, ref_el, **kwargs):
        if ref_el.get_spatial_dimension() != 3:
            raise Exception("Must be a tetrahedron")
        super().__init__(ref_el, **kwargs)


def polynomial_dimension(ref_el, n, continuity=None):
    """Returns the dimension of the space of polynomials of degree no
    greater than n on the reference complex."""
    if n < 0:
        return 0
    if ref_el.get_shape() == reference_element.POINT:
        if n > 0:
            raise ValueError("Only degree zero polynomials supported on point elements.")
        return 1
    top = ref_el.get_topology()

    if isinstance(continuity, dict):
        space_dimension = sum(len(continuity[dim][0]) * len(top[dim]) for dim in top)
    elif continuity == "C0":
        space_dimension = sum(math.comb(n - 1, dim) * len(top[dim]) for dim in top)
    else:
        dim = ref_el.get_spatial_dimension()
        space_dimension = math.comb(n + dim, dim) * len(top[dim])
    return space_dimension


def polynomial_entity_ids(ref_el, n, continuity=None):
    """Maps entites of a cell complex to members of a polynomial basis.

    :arg ref_el: a SimplicialComplex.
    :arg n: the polynomial degree of the expansion set.
    :arg continuity: the continuity of the expansion set.
    :returns: a dict of dicts mapping dimension and entity id to basis functions.
    """
    top = ref_el.get_topology()
    sd = ref_el.get_spatial_dimension()
    entity_ids = {}
    cur = 0
    for dim in sorted(top):
        if isinstance(continuity, dict):
            dofs, = set(len(continuity[dim][entity]) for entity in continuity[dim])
        elif continuity == "C0":
            dofs = math.comb(n - 1, dim)
        else:
            # DG numbering
            dofs = math.comb(n + dim, dim) if dim == sd else 0
        entity_ids[dim] = {}
        for entity in sorted(top[dim]):
            entity_ids[dim][entity] = list(range(cur, cur + dofs))
            cur += dofs
    return entity_ids


def polynomial_cell_node_map(ref_el, n, continuity=None):
    """Maps cells on a simplicial complex to members of a polynomial basis.

    :arg ref_el: a SimplicialComplex.
    :arg n: the polynomial degree of the expansion set.
    :arg continuity: the continuity of the expansion set.
    :returns: a numpy array mapping cell id to basis functions supported on that cell.
    """
    top = ref_el.get_topology()
    sd = ref_el.get_spatial_dimension()

    entity_ids = polynomial_entity_ids(ref_el, n, continuity)
    ref_entity_ids = polynomial_entity_ids(ref_el.construct_subelement(sd), n, continuity)

    num_cells = len(top[sd])
    dofs_per_cell = sum(len(ref_entity_ids[dim][entity])
                        for dim in ref_entity_ids for entity in ref_entity_ids[dim])
    cell_node_map = numpy.zeros((num_cells, dofs_per_cell), dtype=int)
    conn = ref_el.get_cell_connectivity()
    for cell in top[sd]:
        for dim in top:
            for ref_entity, entity in enumerate(conn[cell][dim]):
                ref_dofs = ref_entity_ids[dim][ref_entity]
                cell_node_map[cell, ref_dofs] = entity_ids[dim][entity]
    return cell_node_map


def compute_cell_point_map(ref_el, pts, unique=True, tol=1E-12):
    """Maps cells on a simplicial complex to points.
    Points outside the complex are binned to the nearest cell.

    :arg ref_el: a SimplicialComplex.
    :arg pts: an iterable of physical points on the complex.
    :kwarg unique: Are we assigning a unique cell to points on facets?
    :kwarg tol: the absolute tolerance.
    :returns: a dict mapping cell id to the point ids nearest to that cell.
    """
    top = ref_el.get_topology()
    sd = ref_el.get_spatial_dimension()
    if len(top[sd]) == 1:
        return {0: Ellipsis}

    pts = numpy.asarray(pts)
    if pts.dtype == object:
        return {cell: Ellipsis for cell in sorted(top[sd])}

    # The distance to the nearest cell is equal to the distance to the parent cell
    best = ref_el.get_parent().distance_to_point_l1(pts, rescale=True)
    tol = best + tol

    cell_point_map = {}
    for cell in sorted(top[sd]):
        # Bin points based on l1 distance
        pts_near_cell = ref_el.distance_to_point_l1(pts, entity=(sd, cell), rescale=True) < tol
        if len(pts_near_cell.shape) == 0:
            # singleton case
            if pts_near_cell:
                cell_point_map[cell] = Ellipsis
                if unique:
                    break
        else:
            if unique:
                for other in cell_point_map.values():
                    pts_near_cell[other] = False
            ipts = numpy.where(pts_near_cell)[0]
            if len(ipts) > 0:
                cell_point_map[cell] = ipts
    return cell_point_map


def compute_partition_of_unity(ref_el, pt, unique=True, tol=1E-12):
    """Computes the partition of unity functions for each subcell.

    :arg ref_el: a SimplicialComplex.
    :arg pt: a physical point on the complex.
    :kwarg unique: Are we assigning a unique cell to points on facets?
    :kwarg tol: the absolute tolerance, already adjusted for the caller's
        working precision (see `FIAT.precision.calibrate_tolerance`).
    :returns: a list of (weighted) characteristic functions for each subcell.
    """
    import gem
    sd = ref_el.get_spatial_dimension()
    top = ref_el.get_topology()
    # assert singleton point
    pt = pt.reshape((sd,))
    if isinstance(pt[0], gem.Node):
        import gem as backend
    else:
        import sympy as backend

    # The distance to the nearest cell is equal to the distance to the parent cell
    best = ref_el.get_parent().distance_to_point_l1(pt, rescale=True)
    tol = best + tol

    # Compute characteristic function of each subcell
    otherwise = []
    masks = []
    for cell in sorted(top[sd]):
        # Bin points based on l1 distance
        pt_near_cell = ref_el.distance_to_point_l1(pt, entity=(sd, cell), rescale=True) < tol
        masks.append(backend.Piecewise(*otherwise, (1.0, pt_near_cell), (0.0, True)))
        if unique:
            otherwise.append((0.0, pt_near_cell))
    # If the point is on a facet, divide the characteristic function by the facet multiplicity
    if not unique:
        mult = sum(masks)
        masks = [m / mult for m in masks]
    return masks
