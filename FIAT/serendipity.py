# Copyright (C) 2019 Cyrus Cheng (Imperial College London)
#
# This file is part of FIAT (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by David A. Ham (david.ham@imperial.ac.uk), 2019

from itertools import chain
import numbers
import sympy
from sympy import symbols, legendre, Array, diff, lambdify
import numpy as np
from FIAT.finite_element import FiniteElement
from FIAT.lagrange import Lagrange
from FIAT.dual_set import DualSet
from FIAT.expansions import HypercubeExpansionSet
from FIAT.functional import FrobeniusIntegralMoment
from FIAT.mardal_tai_winther import curl
from FIAT.quadrature import QuadratureRule
from FIAT.quadrature_schemes import create_quadrature
from FIAT.polynomial_set import mis
from FIAT.reference_element import Cell, flatten_reference_cube, make_lattice
from FIAT.pointwise_dual import compute_pointwise_dual

x, y, z = symbols('x y z')
variables = (x, y, z)
leg = legendre


def tr(n):
    if n <= 1:
        return 0
    else:
        return ((n-3)*(n-2))//2


def _replace_numbers_with_symbols(polynomials):
    # Replace numbers with symbols to work around issue with numpy>=1.24.1;
    # see https://github.com/firedrakeproject/fiat/pull/32.
    extra_vars = {}  # map from numbers to symbols
    polynomials_list = []
    for poly in polynomials.tolist():
        if isinstance(poly, numbers.Real):
            if poly not in extra_vars:
                extra_vars[poly] = symbols('num_' + str(len(extra_vars)))
            polynomials_list.append(extra_vars[poly])
        elif isinstance(poly, sympy.core.Expr):
            polynomials_list.append(poly)
        else:
            raise TypeError(f"Unexpected type: {type(poly)}")
    polynomials = Array(polynomials_list)
    return polynomials, extra_vars


class Serendipity(FiniteElement):

    def __new__(cls, ref_el, degree):
        dim = ref_el.get_spatial_dimension()
        if dim == 1:
            return Lagrange(ref_el, degree)
        elif dim == 0:
            raise IndexError("reference element cannot be dimension 0")
        else:
            self = super().__new__(cls)
            return self

    def __init__(self, ref_el, degree):

        flat_el = flatten_reference_cube(ref_el)
        dim = flat_el.get_spatial_dimension()
        flat_topology = flat_el.get_topology()

        verts = flat_el.get_vertices()

        dx = ((verts[-1][0] - x)/(verts[-1][0] - verts[0][0]), (x - verts[0][0])/(verts[-1][0] - verts[0][0]))
        dy = ((verts[-1][1] - y)/(verts[-1][1] - verts[0][1]), (y - verts[0][1])/(verts[-1][1] - verts[0][1]))
        x_mid = 2*x-(verts[-1][0] + verts[0][0])
        y_mid = 2*y-(verts[-1][1] + verts[0][1])
        try:
            dz = ((verts[-1][2] - z)/(verts[-1][2] - verts[0][2]), (z - verts[0][2])/(verts[-1][2] - verts[0][2]))
            z_mid = 2*z-(verts[-1][2] + verts[0][2])
        except IndexError:
            dz = None
            z_mid = None

        entity_ids = {}
        cur = 0
        for top_dim, entities in flat_topology.items():
            entity_ids[top_dim] = {}
            for entity in entities:
                entity_ids[top_dim][entity] = []

        for j in sorted(flat_topology[0]):
            entity_ids[0][j] = [cur]
            cur = cur + 1

        for j in sorted(flat_topology[1]):
            entity_ids[1][j] = list(range(cur, cur + degree - 1))
            cur = cur + degree - 1

        for j in sorted(flat_topology[2]):
            entity_ids[2][j] = list(range(cur, cur + tr(degree)))
            cur = cur + tr(degree)

        if dim == 3:
            IL = i_lambda_0(degree, dx, dy, dz, x_mid, y_mid, z_mid)
            entity_ids[3] = {}
            entity_ids[3][0] = list(range(cur, cur + len(IL)))
            cur = cur + len(IL)
        else:
            IL = []

        VL = v_lambda_0(dim, dx, dy, dz)
        EL = e_lambda_0(degree, dim, dx, dy, dz, x_mid, y_mid, z_mid)
        FL = f_lambda_0(degree, dim, dx, dy, dz, x_mid, y_mid, z_mid)
        s_list = list(chain(VL, EL, FL, IL))
        assert len(s_list) == cur
        formdegree = 0

        self.basis = {(0,)*dim: Array(s_list)}
        polynomials, extra_vars = _replace_numbers_with_symbols(Array(s_list))
        self.basis_callable = {(0,)*dim: [lambdify(variables[:dim], polynomials,
                                                   modules="numpy", dummify=True),
                                          extra_vars]}

        self.flat_el = flat_el
        nodes = [None] * cur
        dual = DualSet(nodes, ref_el, entity_ids)
        super().__init__(ref_el=ref_el, dual=dual, order=degree, formdegree=formdegree)
        self.dual = compute_pointwise_dual(self, unisolvent_pts(ref_el, degree))

    def degree(self):
        return self.order + 1

    def get_coeffs(self):
        raise NotImplementedError(f"get_coeffs not implemented for {type(self).__name__}")

    def tabulate(self, order, points, entity=None):

        if entity is None:
            entity = (self.ref_el.get_dimension(), 0)

        entity_dim, entity_id = entity
        transform = self.ref_el.get_entity_transform(entity_dim, entity_id)
        points = transform(points)

        phivals = {}
        dim = self.ref_el.get_spatial_dimension()
        if dim <= 1:
            raise NotImplementedError('no tabulate method for serendipity elements of dimension 1 or less.')
        if dim >= 4:
            raise NotImplementedError('tabulate does not support higher dimensions than 3.')
        npoints, pointdim = points.shape
        for o in range(order + 1):
            alphas = mis(dim, o)
            for alpha in alphas:
                try:
                    callable, extra_vars = self.basis_callable[alpha]
                except KeyError:
                    polynomials = diff(self.basis[(0,)*dim], *zip(variables, alpha))
                    polynomials, extra_vars = _replace_numbers_with_symbols(polynomials)
                    callable = lambdify(variables[:dim] + tuple(extra_vars.values()), polynomials, modules="numpy", dummify=True)
                    self.basis[alpha] = polynomials
                    self.basis_callable[alpha] = [callable, extra_vars]
                # Can no longer make a numpy array from objects of inhomogeneous shape
                # (unless we specify `dtype==object`);
                # see https://github.com/firedrakeproject/fiat/pull/32.
                #
                # Casting `key`s to float() is needed, otherwise we somehow get the following error:
                #
                # E           TypeError: unsupported type for persistent hash keying: <class 'complex'>
                #
                # ../../lib/python3.8/site-packages/pytools/persistent_dict.py:243: TypeError
                #
                # `key`s have been checked to be numbers.Real.
                extra_arrays = [np.ones((npoints, ), dtype=points.dtype) * float(key) for key in extra_vars]
                phivals[alpha] = callable(*([points[:, i] for i in range(pointdim)] + extra_arrays))
        return phivals

    def value_shape(self):
        return ()


def v_lambda_0(dim, dx, dy, dz):

    if dim == 2:
        VL = [a*b for a in dx for b in dy]
    else:
        VL = [a*b*c for a in dx for b in dy for c in dz]

    return VL


def e_lambda_0(i, dim, dx, dy, dz, x_mid, y_mid, z_mid):

    if dim == 2:
        EL = tuple([-leg(j, y_mid) * dy[0] * dy[1] * a for a in dx for j in range(i-1)] +
                   [-leg(j, x_mid) * dx[0] * dx[1] * b for b in dy for j in range(i-1)])
    else:
        EL = tuple([-leg(j, z_mid) * dz[0] * dz[1] * a * b for b in dx for a in dy for j in range(i-1)] +
                   [-leg(j, y_mid) * dy[0] * dy[1] * a * c for a in dx for c in dz for j in range(i-1)] +
                   [-leg(j, x_mid) * dx[0] * dx[1] * b * c for c in dy for b in dz for j in range(i-1)])

    return EL


def f_lambda_0(i, dim, dx, dy, dz, x_mid, y_mid, z_mid):

    if dim == 2:
        FL = tuple([leg(j, x_mid) * leg(k-4-j, y_mid) * dx[0] * dx[1] * dy[0] * dy[1]
                    for k in range(4, i + 1) for j in range(k-3)])
    else:
        FL = tuple([leg(j, y_mid) * leg(k-4-j, z_mid) * dy[0] * dy[1] * dz[0] * dz[1] * a
                    for a in dx for k in range(4, i + 1) for j in range(k-3)] +
                   [leg(j, z_mid) * leg(k-4-j, x_mid) * dx[0] * dx[1] * dz[0] * dz[1] * b
                    for b in dy for k in range(4, i + 1) for j in range(k-3)] +
                   [leg(j, x_mid) * leg(k-4-j, y_mid) * dx[0] * dx[1] * dy[0] * dy[1] * c
                    for c in dz for k in range(4, i + 1) for j in range(k-3)])

    return FL


def i_lambda_0(i, dx, dy, dz, x_mid, y_mid, z_mid):

    IL = tuple([-leg(l-6-j, x_mid) * leg(j-k, y_mid) * leg(k, z_mid) *
                dx[0] * dx[1] * dy[0] * dy[1] * dz[0] * dz[1]
                for l in range(6, i + 1) for j in range(l-5) for k in range(j+1)])

    return IL


def unisolvent_pts(K, deg):
    flat_el = flatten_reference_cube(K)
    dim = flat_el.get_spatial_dimension()
    if dim == 2:
        return unisolvent_pts_quad(flat_el, deg)
    elif dim == 3:
        return unisolvent_pts_hex(flat_el, deg)
    else:
        raise ValueError("Serendipity only defined for quads and hexes")


def unisolvent_pts_quad(K, deg):
    """Gives a set of unisolvent points for the quad serendipity space of order deg.
    The S element is not dual to these nodes, but a dual basis can be constructed from them."""
    L = K.construct_subelement(1)
    vs = np.asarray(K.vertices)
    pts = [pt for pt in K.vertices]
    Lpts = make_lattice(L.vertices, deg, 1)
    for e in K.topology[1]:
        Fmap = K.get_entity_transform(1, e)
        epts = [tuple(Fmap(pt)) for pt in Lpts]
        pts.extend(epts)
    if deg > 3:
        dx0 = (vs[1, :] - vs[0, :]) / (deg-2)
        dx1 = (vs[2, :] - vs[0, :]) / (deg-2)

        internal_nodes = [tuple(vs[0, :] + dx0 * i + dx1 * j)
                          for i in range(1, deg-2)
                          for j in range(1, deg-1-i)]
        pts.extend(internal_nodes)

    return pts


def unisolvent_pts_hex(K, deg):
    """Gives a set of unisolvent points for the hex serendipity space of order deg.
    The S element is not dual to these nodes, but a dual basis can be constructed from them."""
    L = K.construct_subelement(1)
    F = K.construct_subelement(2)
    vs = np.asarray(K.vertices)
    pts = [pt for pt in K.vertices]
    Lpts = make_lattice(L.vertices, deg, 1)
    for e in K.topology[1]:
        Fmap = K.get_entity_transform(1, e)
        epts = [tuple(Fmap(pt)) for pt in Lpts]
        pts.extend(epts)
    if deg > 3:
        fvs = np.asarray(F.vertices)
        # Planar points to map to each face
        dx0 = (fvs[1, :] - fvs[0, :]) / (deg-2)
        dx1 = (fvs[2, :] - fvs[0, :]) / (deg-2)

        Fpts = [tuple(fvs[0, :] + dx0 * i + dx1 * j)
                for i in range(1, deg-2)
                for j in range(1, deg-1-i)]
        for f in K.topology[2]:
            Fmap = K.get_entity_transform(2, f)
            pts.extend([tuple(Fmap(pt)) for pt in Fpts])
    if deg > 5:
        dx0 = np.asarray([1., 0, 0]) / (deg-4)
        dx1 = np.asarray([0, 1., 0]) / (deg-4)
        dx2 = np.asarray([0, 0, 1.]) / (deg-4)

        Ipts = [tuple(vs[0, :] + dx0 * i + dx1 * j + dx2 * k)
                for i in range(1, deg-4)
                for j in range(1, deg-3-i)
                for k in range(1, deg-2-i-j)]
        pts.extend(Ipts)

    return pts


def serendipity_factors(expansion: HypercubeExpansionSet, degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Return the interval factors of the serendipity basis.

    Parameters
    ----------
    expansion : FIAT.expansions.HypercubeExpansionSet
        Expansion on the reference cube.
    degree : int
        Maximum total degree of the products.

    Returns
    -------
    P, B, H : numpy.ndarray
        Coefficients of shifted Legendre polynomials, their products with
        :math:`x(1-x)`, and the two linear vertex functions. Index each
        array by axis and polynomial number, then multiply one factor per
        axis to obtain the coefficients of a product.
    """
    indices = expansion.indices(degree).T
    P = np.eye(degree + 1)
    H = np.stack((P[0] - P[1], P[0] + P[1])) / 2
    B = np.zeros((degree - 1, degree + 1))
    # Expand x(1-x) = (P_0 - P_2)/6 on the unit interval.
    for i, row in enumerate(B):
        row[:i+3] = np.polynomial.legendre.legmul(P[i], [1/6, 0, -1/6])
    return tuple(A.T[indices].transpose(0, 2, 1) for A in (P, B, H))


class SerendipityDualSet(DualSet):
    r"""Moments for vector proxies of serendipity differential forms.

    Use Arnold and Awanou, *Finite element differential forms on cubical
    meshes*, (21), and Gillette and Kloefkorn, *Trimmed serendipity finite
    element differential forms*, (4.1).
    """

    def __init__(self, ref_el: Cell, degree: int, mapping: str, trimmed: bool) -> None:
        cube = flatten_reference_cube(ref_el)
        sd = cube.get_spatial_dimension()
        hdiv = mapping == "contravariant piola"
        k = sd - 1 if hdiv else 1
        top = cube.get_topology()
        entity_ids = {d: {e: [] for e in entities} for d, entities in top.items()}
        nodes = []

        for d in range(k, sd + 1):
            # Test the trace against P_p Lambda^{d-k} and, for trimmed
            # forms, d H_{p+2} Lambda^{d-k-1}.
            p = degree - int(trimmed) - 2 * (d - k)
            enrich = trimmed and d > k
            if p + int(enrich) < 0:
                continue
            facet = cube.construct_subelement(d)
            Q = create_quadrature(facet, degree + p + int(enrich))
            points = Q.get_points()
            expansion = HypercubeExpansionSet(facet)
            tests = []
            if p >= 0:
                P = expansion.tabulate(p, points)
                components = 1 if d == k else d
                tests.extend((v[:, None] * phi) for v in np.eye(components) for phi in P)
            if enrich:
                # Take the highest degree shell modulo the lower moments.
                start = expansion.get_num_members(p + 1)
                jet = expansion._tabulate(p + 2, points, 1)
                grad = np.stack([jet[a][start:] for a in mis(d, 1)], axis=1)
                if hdiv:
                    tests.extend(grad)
                elif d == 2:
                    tests.extend(curl({a: v[start:] for a, v in jet.items()}))
                else:
                    # Eliminate the gradient kernel of curl. Use potentials
                    # (0, q, r) where q depends on x and r on x or y.
                    indices = expansion.indices(p + 2)[start:]
                    for i in range(1, d):
                        G = grad[indices[:, :i].any(axis=1)]
                        tests.extend(np.cross(G, np.eye(d)[i], axisa=1, axisc=1))

            for e in sorted(top[d]):
                transform = cube.get_entity_transform(d, e)
                rule = QuadratureRule(cube, transform(points), Q.get_weights())
                if hdiv and d == k:
                    directions = cube.compute_reference_normal(d, e)[None, :]
                else:
                    directions = transform(np.eye(d)) - transform(np.zeros(d))
                first = len(nodes)
                nodes.extend(FrobeniusIntegralMoment(ref_el, rule, directions.T @ phi) for phi in tests)
                entity_ids[d][e] = list(range(first, len(nodes)))

        super().__init__(nodes, ref_el, entity_ids)
