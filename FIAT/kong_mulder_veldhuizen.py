# Copyright (C) 2020 Robert C. Kirby (Baylor University)
#
# contributions by Keith Roberts (University of São Paulo)
# and Alexandre Olender (University of São Paulo)
#
# This file is part of FIAT (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
from FIAT import finite_element, functional, dual_set
from FIAT.bernstein import bubble, polynomials
from FIAT.check_format_variant import parse_lagrange_variant
from FIAT.quadrature_schemes import create_quadrature
from FIAT.reference_element import LINE, TRIANGLE, TETRAHEDRON
from functools import partial


def KongMulderVeldhuizenMonomials(sd, degree):
    """Return the barycentric monomials of the KMV space of a given degree.

    The space is made of the polynomials of a given degree enriched with
    bubbles, as in the references.  The ``degree`` attribute of the result is
    the embedded superdegree of the space.
    """
    P = partial(polynomials, sd)
    if sd == 1:
        spaces = {degree: P(degree)}
    elif sd == 2:
        # Chin-Joe-Kong, Mulder and Van Veldhuizen; Mulder
        cell_bubble = bubble(sd, 2)
        spaces = {
            1: P(1),
            2: P(2) + cell_bubble,
            3: P(3) + cell_bubble * P(1),
            4: P(4) + cell_bubble * P(2),
            5: P(5) + cell_bubble * P(4),
            6: P(6) + cell_bubble * P(5),
        }
    elif sd == 3:
        # Geevers, Mulder and Van der Vegt, Tables 1, 2 and 3
        face_bubble = bubble(sd, 2)
        cell_bubble = bubble(sd, 3)
        spaces = {
            1: P(1),
            2: P(2) + face_bubble + cell_bubble,
            3: P(3) + face_bubble * P(1) + cell_bubble * P(1),
            4: (P(4) + face_bubble * P(2) + cell_bubble * P(2)
                + face_bubble**2 + cell_bubble * face_bubble + cell_bubble**2),
        }
    else:
        spaces = {}

    if degree not in spaces:
        raise ValueError(f"KMV degree {degree} is not available in {sd} dimensions.")
    return spaces[degree]


def KongMulderVeldhuizenSpace(ref_el, degree):
    """Return the KMV space of a given degree on a reference simplex."""
    sd = ref_el.get_spatial_dimension()
    return KongMulderVeldhuizenMonomials(sd, degree).span(ref_el)


class KongMulderVeldhuizenDualSet(dual_set.DualSet):
    """The dual basis for KMV simplical elements."""

    def __init__(self, ref_el, degree):
        Q = create_quadrature(ref_el, degree, scheme="KMV")
        points = Q.get_points()
        entity_ids = ref_el.point_entity_ids(points)
        nodes = [functional.PointEvaluation(ref_el, x) for x in points]
        super().__init__(nodes, ref_el, entity_ids)


class KongMulderVeldhuizen(finite_element.CiarletElement):
    """The "lumped" simplical finite element (NB: requires custom quad. "KMV" points to achieve a diagonal mass matrix).

    References
    ----------

    Higher-order triangular and tetrahedral finite elements with mass
    lumping for solving the wave equation
    M. J. S. CHIN-JOE-KONG, W. A. MULDER and M. VAN VELDHUIZEN

    HIGHER-ORDER MASS-LUMPED FINITE ELEMENTS FOR THE WAVE EQUATION
    W.A. MULDER

    NEW HIGHER-ORDER MASS-LUMPED TETRAHEDRAL ELEMENTS
    S. GEEVERS, W.A. MULDER, AND J.J.W. VAN DER VEGT

    More Continuous Mass-Lumped Triangular Finite Elements
    W. A. MULDER

    """

    def __init__(self, ref_el, degree, variant=None):
        splitting, variant = parse_lagrange_variant(variant)
        if splitting:
            ref_el = splitting(ref_el)

        if ref_el.shape not in {LINE, TRIANGLE, TETRAHEDRON}:
            raise ValueError("KMV is only valid for simplices of dimension <= 3.")
        if degree > 6 and ref_el.shape == TRIANGLE:
            raise NotImplementedError("Only P < 7 for triangles are implemented.")
        if degree > 4 and ref_el.shape == TETRAHEDRON:
            raise NotImplementedError("Only P < 5 for tetrahedra are implemented.")
        S = KongMulderVeldhuizenSpace(ref_el, degree)

        dual = KongMulderVeldhuizenDualSet(ref_el, degree)
        formdegree = 0  # 0-form
        super().__init__(S, dual, S.degree, formdegree)
