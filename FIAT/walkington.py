# Copyright (C) 2025 Pablo D. Brubeck
#
# This file is part of FIAT (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

# This is not quite Walkington, but is 65-dofs and includes 20 extra constraint
# functionals.  The first 45 basis functions are the reference element
# bfs, but the extra 20 are used in the transformation theory.
# The reduced element has 64 dofs.  It drops the barycenter dof, and its
# 4 face moments against the quartic bubble join the 20 extra constraints.

from FIAT import finite_element, polynomial_set, macro
from FIAT.bernstein import BernsteinPolynomialSet
from FIAT.dual_set import DualSet
from FIAT.functional import (
    PointEvaluation, PointDerivative,
    IntegralMomentOfDerivative,
)
from FIAT.reference_element import Simplex, TETRAHEDRON
from FIAT.quadrature import FacetQuadratureRule
from FIAT.quadrature_schemes import create_quadrature
from FIAT.hierarchical import make_projected_bubble_moments
from FIAT.jacobi import eval_jacobi
import numpy


class WalkingtonDualSet(DualSet):
    def __init__(self, ref_el, degree, reduced=False):
        top = ref_el.get_topology()
        sd = ref_el.get_spatial_dimension()
        entity_ids = {dim: {entity: [] for entity in top[dim]} for dim in top}
        nodes = []

        # Vertex dofs: second order jet
        for v in sorted(top[0]):
            cur = len(nodes)
            x, = ref_el.make_points(0, v, degree)
            nodes.append(PointEvaluation(ref_el, x))

            # first and second derivatives
            nodes.extend(PointDerivative(ref_el, x, alpha)
                         for i in (1, 2) for alpha in polynomial_set.mis(sd, i))
            entity_ids[0][v].extend(range(cur, len(nodes)))

        # Face dofs: moments or normal derivative
        ref_face = ref_el.construct_subelement(2)
        if reduced:
            Q_face, phis = make_projected_bubble_moments(ref_face, degree-2, interpolant_deg=degree-1)
            f_at_qpts = phis[-1]
        else:
            Q_face = create_quadrature(ref_face, degree-1)
            f_at_qpts = numpy.ones(Q_face.get_weights().shape)
        for face in sorted(top[2]):
            cur = len(nodes)
            Q = FacetQuadratureRule(ref_el, 2, face, Q_face, avg=True)
            n = ref_el.compute_normal(face)
            nodes.append(IntegralMomentOfDerivative(ref_el, Q, f_at_qpts, n))
            entity_ids[2][face].extend(range(cur, len(nodes)))

        if not reduced:
            # Interior dof: point evaluation at barycenter
            for entity in top[sd]:
                cur = len(nodes)
                x, = ref_el.make_points(sd, entity, sd+1)
                nodes.append(PointEvaluation(ref_el, x))
                entity_ids[sd][entity].extend(range(cur, len(nodes)))

        # Constraint dofs
        # Face-edge constraint: the normal derivative along an edge within
        # each of its faces is cubic, attached to the edge
        edges = ref_el.get_connectivity()[(2, 1)]
        ref_edge = ref_el.construct_subelement(1)
        Q_edge = create_quadrature(ref_edge, 2*(degree-1))
        x = ref_edge.compute_barycentric_coordinates(Q_edge.get_points())
        leg4_at_qpts = eval_jacobi(0, 0, 4, x[:, 1] - x[:, 0])
        # Face constraint: normal derivative drops to degree-2
        Q_face, phis = make_projected_bubble_moments(ref_face, degree-2)
        phi = phis[-1]

        for face in sorted(top[2]):
            thats = ref_el.compute_tangents(sd-1, face)
            nface = -numpy.cross(*thats)
            nface /= numpy.linalg.norm(nface)

            for e in sorted(edges[face]):
                Q = FacetQuadratureRule(ref_el, 1, e, Q_edge, avg=True)
                te = ref_el.compute_edge_tangent(e)
                nfe = numpy.cross(te, nface)
                nfe /= numpy.linalg.norm(nfe)
                entity_ids[1][e].append(len(nodes))
                nodes.append(IntegralMomentOfDerivative(ref_el, Q, leg4_at_qpts, nfe))

            cur = len(nodes)
            Q = FacetQuadratureRule(ref_el, 2, face, Q_face, avg=True)
            nodes.extend(IntegralMomentOfDerivative(ref_el, Q, phi, nface, t) for t in thats)
            entity_ids[2][face].extend(range(cur, len(nodes)))

        super().__init__(nodes, ref_el, entity_ids)


def WalkingtonSpace(ref_el: Simplex, degree: int = 5, reduced: bool = False) -> polynomial_set.PolynomialSet:
    """Return the extended Walkington space on the Alfeld split.

    Parameters
    ----------
    ref_el : FIAT.reference_element.Simplex
        The reference tetrahedron.
    degree : int, optional
        The polynomial degree, which must be 5.
    reduced : bool, optional
        Determine the barycenter value from the vertex jets.

    Returns
    -------
    FIAT.polynomial_set.PolynomialSet
        A basis for the extended space.
    """
    if ref_el.get_shape() != TETRAHEDRON:
        raise ValueError("Walkington only defined on tetrahedron")
    if degree != 5:
        raise ValueError("Walkington only defined for degree=5.")

    ref_complex = macro.AlfeldSplit(ref_el)
    poly_set = BernsteinPolynomialSet(ref_complex, degree, order=1, vorder=4)
    if reduced:
        dim = ref_el.get_spatial_dimension()
        point, = ref_el.make_points(dim, 0, dim+1)
        constraints = {point: (ref_el.get_vertices(), (1, 2/3, 1/3))}
        poly_set = polynomial_set.TaylorConstrainedPolynomialSet(poly_set, constraints)
    return poly_set


class Walkington(finite_element.CiarletElement):
    """The Walkington C1 macroelement.

    The reduced element determines the barycenter value from the vertex
    jets, so that it still contains the cubics."""

    def __init__(self, ref_el, degree=5, reduced=False):
        poly_set = WalkingtonSpace(ref_el, degree, reduced=reduced)
        dual = WalkingtonDualSet(ref_el, degree, reduced=reduced)
        super().__init__(poly_set, dual, degree)
