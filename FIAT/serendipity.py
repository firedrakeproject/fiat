# Copyright (C) 2019 Cyrus Cheng (Imperial College London)
#
# This file is part of FIAT (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by David A. Ham (david.ham@imperial.ac.uk), 2019

from itertools import product

import numpy as np

from FIAT.dual_set import DualSet
from FIAT.expansions import HypercubeExpansionSet
from FIAT.finite_element import CiarletElement
from FIAT.functional import FrobeniusIntegralMoment, PointEvaluation
from FIAT.lagrange import Lagrange
from FIAT.mardal_tai_winther import curl
from FIAT.polynomial_set import PolynomialSet, mis
from FIAT.quadrature import QuadratureRule
from FIAT.quadrature_schemes import create_quadrature
from FIAT.reference_element import Cell, flatten_reference_cube, is_hypercube, make_lattice, multiindex_equal


class SerendipityPolynomialSet(PolynomialSet):
    r"""Scalar serendipity space :math:`\mathcal{S}_r\Lambda^0` in entity order.

    Parameters
    ----------
    ref_el : FIAT.reference_element.Cell
        Reference quadrilateral or hexahedron.
    degree : int
        Order :math:`r` of the space.

    Attributes
    ----------
    entity_ids : dict
        Indices of the basis functions associated with each entity.
    """

    def __init__(self, ref_el: Cell, degree: int) -> None:
        dim = ref_el.get_spatial_dimension()
        if degree < 1 or dim not in (2, 3) or not is_hypercube(ref_el) or ref_el.is_macrocell():
            raise ValueError("Serendipity requires a quadrilateral or hexahedron and degree >= 1")
        cube = flatten_reference_cube(ref_el)
        expansion = HypercubeExpansionSet(cube)
        total_degree = degree + dim - 1

        # Expand the interval bubbles and vertex functions in shifted Legendre polynomials.
        degrees = np.array([a for r in range(total_degree + 1) for a in multiindex_equal(dim, r)]).T
        P = np.eye(total_degree + 1)
        H = np.stack((P[0] - P[1], P[0] + P[1])) / 2
        B = np.zeros((total_degree - 1, total_degree + 1))
        # Expand x(1-x) = (P_0 - P_2)/6 on the unit interval.
        for i, row in enumerate(B):
            row[:i+3] = np.polynomial.legendre.legmul(P[i], [1/6, 0, -1/6])
        B, H = (A.T[degrees].transpose(0, 2, 1) for A in (B, H))

        # Extend each entity bubble by the vertex factors in the fixed directions.
        vertices = list(product(range(2), repeat=dim))
        basis = []
        entity_ids = {}
        for d, entities in cube.get_topology().items():
            entity_ids[d] = {}
            for e, ids in entities.items():
                start = len(basis)
                a, b = vertices[ids[0]], vertices[ids[-1]]
                free = [i for i in range(dim) if a[i] != b[i]]
                fixed = [H[i, a[i]] for i in range(dim) if a[i] == b[i]]
                extension = (-1)**d * np.prod(fixed, axis=0)
                if d == 0:
                    basis.append(extension)
                else:
                    # Order the face coordinates cyclically as (y,z), (z,x), (x,y).
                    if d == 2 and free == [0, 2]:
                        free.reverse()
                    for r in range(degree - 2*d + 1):
                        powers = mis(d, r)
                        if d == 2:
                            powers.reverse()
                        for alpha in powers:
                            basis.append(extension * np.prod([B[i, j] for i, j in zip(free, alpha)], axis=0))
                entity_ids[d][e] = list(range(start, len(basis)))

        super().__init__(cube, degree, total_degree, expansion, np.array(basis))
        self.entity_ids = entity_ids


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


class SerendipityDualSet(DualSet):
    """Serendipity moments from Arnold and Awanou (21) and Gillette and Kloefkorn (4.1)."""

    def __init__(self, ref_el: Cell, degree: int, mapping: str, trimmed: bool) -> None:
        cube = flatten_reference_cube(ref_el)
        sd = cube.get_spatial_dimension()
        hdiv = mapping == "contravariant piola"
        k = sd - 1 if hdiv else 1
        top = cube.get_topology()
        entity_ids = {d: {e: [] for e in entities} for d, entities in top.items()}
        nodes = []

        for d in range(k, sd + 1):
            p = degree - 2 * (d - k) - trimmed
            enrich = trimmed and d > k
            moment_degree = p + 1 if enrich else p
            if moment_degree < 0:
                continue

            facet = cube.construct_subelement(d)
            Q_ref = create_quadrature(facet, degree + moment_degree)
            points = Q_ref.get_points()
            P = HypercubeExpansionSet(facet)
            tab = P._tabulate(p + 2 if enrich else p, points, order=int(enrich))
            values = tab[(0,) * d][:P.get_num_members(p)]
            components = np.eye(1 if d == k else d)
            phis = [np.outer(v, phi) for v in components for phi in values]

            if enrich:
                start = P.get_num_members(p + 1)
                H = {a: v[start:] for a, v in tab.items()}
                grad = np.stack([H[a] for a in mis(d, 1)], axis=1)
                if hdiv:
                    phis.extend(grad)
                elif d == 2:
                    phis.extend(curl(H))
                else:
                    # Remove the gradient kernel of curl.
                    powers = np.array(list(multiindex_equal(d, p + 2)))
                    for i in range(1, d):
                        keep = powers[:, :i].any(axis=1)
                        phis.extend(np.cross(grad[keep], components[i], axisa=1, axisc=1))

            for e in sorted(top[d]):
                cur = len(nodes)
                transform = cube.get_entity_transform(d, e)
                Q = QuadratureRule(cube, transform(points), Q_ref.get_weights())
                directions = transform(np.eye(d)) - transform(np.zeros(d))
                if hdiv and d == k:
                    normal = [np.linalg.det(np.vstack((directions, v))) for v in np.eye(sd)]
                    directions = np.array([normal])
                nodes.extend(FrobeniusIntegralMoment(ref_el, Q, directions.T @ phi) for phi in phis)
                entity_ids[d][e] = list(range(cur, len(nodes)))

        super().__init__(nodes, ref_el, entity_ids)


class Serendipity(CiarletElement):
    """Scalar serendipity on squares and cubes (Gillette, Kloefkorn and Sanders, Tables 3.1 and 3.2)."""

    def __new__(cls, ref_el, degree):
        if ref_el.get_spatial_dimension() == 1:
            return Lagrange(ref_el, degree)
        return super().__new__(cls)

    def __init__(self, ref_el: Cell, degree: int) -> None:
        poly_set = SerendipityPolynomialSet(ref_el, degree)
        cube = poly_set.get_reference_element()
        nodes = [PointEvaluation(ref_el, pt) for pt in unisolvent_pts(cube, degree)]
        dual = DualSet(nodes, ref_el, poly_set.entity_ids)
        super().__init__(poly_set, dual, degree, formdegree=0, ref_complex=ref_el, recombine_dual=True)
