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
from functools import partial, reduce
from operator import add


def KongMulderVeldhuizenMonomialSet(sd, degree):
    """Return the barycentric monomials of the KMV space of a given degree.

    The space is made of the polynomials of a given degree enriched with
    bubbles, as in the references.  The ``degree`` attribute of the result is
    the embedded superdegree of the space.
    """
    P = partial(polynomials, sd)
    if sd == 1:
        return P(degree)

    max_degree = 6 if sd == 2 else 4
    if not (sd in (2, 3) and 0 < degree <= max_degree):
        raise ValueError(f"KMV degree {degree} is not available in {sd} dimensions.")

    shift = 1 if degree > 4 else 2

    bubbles = reduce(add, (bubble(sd, sd - codim) for codim in range(sd - 1)))
    space = P(degree) + bubbles * P(degree - shift)
    if sd == 3 and degree == 4:
        space += bubbles**2
    return space


def KongMulderVeldhuizenSpace(ref_el, degree):
    """Return the KMV space of a given degree on a reference simplex."""
    sd = ref_el.get_spatial_dimension()
    return KongMulderVeldhuizenMonomialSet(sd, degree).span(ref_el)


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
