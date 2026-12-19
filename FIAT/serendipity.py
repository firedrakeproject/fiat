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
from FIAT.reference_element import Cell, flatten_reference_cube, is_hypercube, make_lattice


def SerendipitySpace(ref_el: Cell, degree: int) -> tuple[PolynomialSet, dict[int, dict[int, list[int]]]]:
    r"""Return the scalar serendipity space :math:`\mathcal{S}_r\Lambda^0`.

    Parameters
    ----------
    ref_el : FIAT.reference_element.Cell
        Reference quadrilateral or hexahedron.
    degree : int
        Order :math:`r` of the space.

    Returns
    -------
    FIAT.polynomial_set.PolynomialSet
        Polynomial basis in entity order.
    dict
        Indices of the basis functions associated with each entity.
    """
    dim = ref_el.get_spatial_dimension()
    if degree < 1 or dim not in (2, 3) or not is_hypercube(ref_el):
        raise ValueError("Serendipity requires a quadrilateral or hexahedron and degree >= 1")
    cube = flatten_reference_cube(ref_el)
    expansion = HypercubeExpansionSet(cube)
    total_degree = degree + dim - 1
    _, B, H = serendipity_factors(expansion, total_degree)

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

    poly_set = PolynomialSet(cube, degree, total_degree, expansion, np.array(basis))
    return poly_set, entity_ids


class Serendipity(CiarletElement):
    """Scalar serendipity on squares and cubes (Gillette, Kloefkorn and Sanders, Tables 3.1 and 3.2)."""

    def __new__(cls, ref_el, degree):
        if ref_el.get_spatial_dimension() == 1:
            return Lagrange(ref_el, degree)
        return super().__new__(cls)

    def __init__(self, ref_el: Cell, degree: int) -> None:
        poly_set, entity_ids = SerendipitySpace(ref_el, degree)
        cube = poly_set.get_reference_element()
        nodes = [PointEvaluation(ref_el, pt) for pt in unisolvent_pts(cube, degree)]
        dual = DualSet(nodes, ref_el, entity_ids)
        super().__init__(poly_set, dual, degree, formdegree=0, ref_complex=ref_el, recombine_dual=True)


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


def SerendipityGradientSpace(ref_el: Cell, degree: int) -> PolynomialSet:
    r"""Return the gradients :math:`d\mathcal{J}_r\Lambda^0` modulo :math:`\mathcal{P}_{r-1}\Lambda^1`.

    Parameters
    ----------
    ref_el : FIAT.reference_element.Cell
        Reference quadrilateral or hexahedron.
    degree : int
        Order :math:`r` of the scalar serendipity space.

    Returns
    -------
    FIAT.polynomial_set.PolynomialSet
        Gradients of the scalar serendipity supplement.
    """
    dim = ref_el.get_spatial_dimension()
    if degree < 1 or dim not in (2, 3) or not is_hypercube(ref_el):
        raise ValueError("Serendipity requires a quadrilateral or hexahedron and degree >= 1")
    cube = flatten_reference_cube(ref_el)
    expansion = HypercubeExpansionSet(cube)
    total_degree = degree + dim - 1
    # Select the products of superlinear degree at most r outside P_r.
    indices = expansion.indices(total_degree)
    superlinear = np.where(indices == 1, 0, indices).sum(axis=1)
    supplement = (indices.sum(axis=1) > degree) & (superlinear <= degree)
    stop = expansion.get_num_members(total_degree - 1)
    gradients = expansion.get_dmats(total_degree)[:, :stop, supplement]
    return PolynomialSet(cube, degree - 1, total_degree - 1, expansion, np.moveaxis(gradients, -1, 0))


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
                directions = transform(np.eye(d)) - transform(np.zeros(d))
                if hdiv and d == k:
                    # Orient the normal by the facet coordinates so that adjacent
                    # cells use the same sign for a shared flux.
                    normal = [np.linalg.det(np.vstack((directions, v))) for v in np.eye(sd)]
                    directions = np.array([normal])
                first = len(nodes)
                nodes.extend(FrobeniusIntegralMoment(ref_el, rule, directions.T @ phi) for phi in tests)
                entity_ids[d][e] = list(range(first, len(nodes)))

        super().__init__(nodes, ref_el, entity_ids)
