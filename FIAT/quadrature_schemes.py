"""Quadrature schemes on cells

This module generates quadrature schemes on reference cells that integrate
exactly a polynomial of a given degree using a specified scheme.

Scheme options are:

  scheme="default"

  scheme="canonical" (collapsed Gauss scheme)

Background on the schemes:

  Keast rules for tetrahedra:
    Keast, P. Moderate-degree tetrahedral quadrature formulas, Computer
    Methods in Applied Mechanics and Engineering 55(3):339-348, 1986.
    http://dx.doi.org/10.1016/0045-7825(86)90059-9

  Xiao-Gimbutas rules for simplices:
    Xiao, H., and Gimbutas, Z. A numerical algorithm for the construction of
    efficient quadrature rules in two and higher dimensions, Computers &
    mathematics with applications 59(2): 663-676, 2010.
"""

# Copyright (C) 2011 Garth N. Wells
# Copyright (C) 2016 Miklos Homolya
#
# This file is part of FIAT (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# First added:  2011-04-19
# Last changed: 2011-04-19

from collections.abc import Sequence
from itertools import permutations

import numpy

from FIAT.quadrature import (FacetQuadratureRule,
                             GaussLobattoLegendreQuadratureLineRule,
                             QuadratureRule, make_quadrature,
                             make_tensor_product_quadrature, map_quadrature)
from FIAT.reference_element import (HEXAHEDRON, QUADRILATERAL, TENSORPRODUCT,
                                    TETRAHEDRON, TRIANGLE, symmetric_simplex, ufc_simplex)
from FIAT.macro import MacroQuadratureRule


def create_quadrature(ref_el, degree, scheme="default", entity=None):
    """
    Generate quadrature rule for given reference element that will integrate a
    polynomial of order 'degree' exactly.

    For low-degree polynomials on triangles (<=50) and tetrahedra (<=15), this uses
    hard-coded rules, otherwise it falls back to a collapsed Gauss scheme on
    simplices.  On tensor-product cells, it is a tensor-product quadrature rule
    of the subcells.

    :arg ref_el: The FIAT cell to create the quadrature for.
    :arg degree: The degree of polynomial that the rule should integrate exactly.
    :kwarg scheme: The quadrature scheme, can be choosen from ["default", "canonical", "KMV"]
        "default" -> hard-coded scheme for low degree and collapsed Gauss scheme for high degree,
        "canonical" -> collapsed Gauss scheme,
        "KMV" -> spectral lumped scheme for low degree (<=6 on triangles, <=4 on tetrahedra).
    :kwarg entity: A tuple of entity dimension and entity id specifying the
        integration domain. If not provided, the domain is the entire cell.
    """
    if entity is not None:
        dimension, entity_id = entity
        sub_el = ref_el.construct_subelement(dimension)
        Q_ref = create_quadrature(sub_el, degree, scheme=scheme)
        return FacetQuadratureRule(ref_el, dimension, entity_id, Q_ref)

    if ref_el.is_macrocell():
        dimension = ref_el.get_dimension()
        sub_el = ref_el.construct_subelement(dimension)
        Q_ref = create_quadrature(sub_el, degree, scheme=scheme)
        return MacroQuadratureRule(ref_el, Q_ref)

    if ref_el.get_shape() == TENSORPRODUCT:
        try:
            degree = tuple(degree)
        except TypeError:
            degree = (degree,) * len(ref_el.cells)

        assert len(ref_el.cells) == len(degree)
        quad_rules = [create_quadrature(c, d, scheme)
                      for c, d in zip(ref_el.cells, degree)]
        return make_tensor_product_quadrature(*quad_rules)

    if ref_el.get_shape() in [QUADRILATERAL, HEXAHEDRON]:
        return create_quadrature(ref_el.product, degree, scheme)

    if degree < 0:
        raise ValueError("Need positive degree, not %d" % degree)

    if scheme == "default":
        if ref_el.get_shape() == TRIANGLE:
            return _triangle_scheme(ref_el, degree)
        elif ref_el.get_shape() == TETRAHEDRON:
            return _tetrahedron_scheme(ref_el, degree)
        else:
            return _fiat_scheme(ref_el, degree)
    elif scheme == "canonical":
        return _fiat_scheme(ref_el, degree)
    elif scheme == "KMV":  # Kong-Mulder-Veldhuizen scheme
        return _kmv_lump_scheme(ref_el, degree)
    else:
        raise ValueError("Unknown quadrature scheme: %s." % scheme)


def _fiat_scheme(ref_el, degree):
    """Get quadrature scheme from FIAT interface"""

    # Number of points per axis for exact integration
    num_points_per_axis = (degree + 1 + 1) // 2

    # Create and return FIAT quadrature rule
    return make_quadrature(ref_el, num_points_per_axis)


def simplex_barycentric_orbit(barycentric: Sequence) -> list[tuple]:
    """Return the orbit of a barycentric tuple under the simplex symmetries.

    The affine maps of a simplex onto itself permute its barycentric
    coordinates, so the orbit is the set of distinct permutations of the
    tuple. Symmetric quadrature rules assign the same weight to every
    point in an orbit.

    Parameters
    ----------
    barycentric : Sequence
        A tuple with one entry per vertex of the simplex, such as the
        barycentric coordinates of a point or the exponents of a
        barycentric monomial.

    Returns
    -------
    list[tuple]
        The distinct permutations of ``barycentric``, in lexicographic
        order.
    """
    return sorted(set(permutations(tuple(barycentric))))


def _kmv_lump_scheme(ref_el, degree):
    """Specialized quadrature schemes for KMV simplicial elements (P <= 6 on triangles, P <= 4 on tetrahedra)."""

    sd = ref_el.get_spatial_dimension()
    if sd == 1:
        num_points = degree + 1
        return GaussLobattoLegendreQuadratureLineRule(ref_el, num_points)
    elif sd > 3:
        raise ValueError("Dimension not supported")

    # Each weight is shared by the orbit of a barycentric point under the
    # symmetries of the simplex
    T = ufc_simplex(sd)
    if degree == 1:
        orbits = [((1,) + (0,) * sd, T.volume() / (sd + 1))]

    elif sd == 2:
        if degree == 2:
            orbits = [
                ((1, 0, 0), 1 / 40),
                ((0.5, 0.5, 0), 1 / 15),
                ((1 / 3, 1 / 3, 1 / 3), 9 / 40),
            ]
        elif degree == 3:
            a = 0.2934695559090401
            b = 0.2073451756635909
            orbits = [
                ((1, 0, 0), 0.007436456512410291),
                ((a, 1 - a, 0), 0.02442084061702551),
                ((b, b, 1 - 2 * b), 0.1103885289202054),
            ]
        elif degree == 4:
            a = 0.2113248654051871
            b1 = 0.4247639617258106
            b2 = 0.130791593829745
            orbits = [
                ((1, 0, 0), 0.003174603174603175),
                ((0.5, 0.5, 0), 0.0126984126984127),
                ((a, 1 - a, 0), 0.01071428571428571),
                ((b1, b1, 1 - 2 * b1), 0.07878121446939182),
                ((b2, b2, 1 - 2 * b2), 0.05058386489568756),
            ]
        elif degree == 5:
            a1 = 0.3632980741536860
            a2 = 0.1322645816327140
            b1 = 0.4578368380791611
            b2 = 0.2568591072619591
            b3 = 0.5752768441141011e-01
            c = 0.7819258362551702e-01
            d = 0.2210012187598900
            orbits = [
                ((1, 0, 0), 0.7094239706792450e-03),
                ((a1, 1 - a1, 0), 0.6190565003676629e-02),
                ((a2, 1 - a2, 0), 0.3480578640489211e-02),
                ((b1, b1, 1 - 2 * b1), 0.3453043037728279e-01),
                ((b2, b2, 1 - 2 * b2), 0.4590123763076286e-01),
                ((b3, b3, 1 - 2 * b3), 0.1162613545961757e-01),
                ((c, d, 1 - c - d), 0.2727857596999626e-01),
            ]
        elif degree == 6:
            a1 = 8.29411811106452e-2
            a2 = 2.68649695592714e-1
            b1 = 4.68059729056814e-1
            b2 = 7.93088545089875e-2
            b3 = 3.92931636618867e-1
            c1 = 2.48172758709406e-1
            c2 = 1.56582066033687e-1
            d1 = 6.99812197147049e-1
            d2 = 2.43089592364562e-1
            orbits = [
                ((1, 0, 0), 5.35113520281665e-4),
                ((0.5, 0.5, 0), 4.29435346026293e-3),
                ((a1, 1 - a1, 0), 3.02990950926060e-3),
                ((a2, 1 - a2, 0), 3.16396316646563e-3),
                ((b1, b1, 1 - 2 * b1), 2.43035184285235e-2),
                ((b2, b2, 1 - 2 * b2), 1.66312091329395e-2),
                ((b3, b3, 1 - 2 * b3), 3.42178857644876e-2),
                ((c1, d1, 1 - c1 - d1), 1.73480160090330e-2),
                ((c2, d2, 1 - c2 - d2), 1.98004044953264e-2),
            ]
        else:
            raise ValueError("Degree not supported")

    elif sd == 3:
        if degree == 2:
            orbits = [
                ((1, 0, 0, 0), 17 / 5040),
                ((0.5, 0.5, 0, 0), 2 / 315),
                ((1 / 3, 1 / 3, 1 / 3, 0), 9 / 560),
                ((0.25, 0.25, 0.25, 0.25), 16 / 315),
            ]
        elif degree == 3:
            a = 0.21548220313557542
            orbits = [
                ((1, 0, 0, 0), 0.00068688236002531922325120561367839),
                ((0.685789657581967, 0.314210342418033, 0, 0), 0.0015107814913526136472998739890272),
                ((a, a, 0.5690355937288492, 0), 0.0050062894680040258624242888174649),
                ((1 / 6, 1 / 6, 1 / 6, 0.5), 0.021428571428571428571428571428571),
            ]
        elif degree == 4:
            # Geevers, Mulder and van der Vegt, Table 3 (65 nodes)
            a = 0.1724919407749086
            b1 = 0.1474177969013686
            b2 = 0.4540395272271067
            c1 = 0.1282209316290979
            c2 = 0.3124061452070811
            d = 0.08742182088664353
            orbits = [
                ((0, 0, 0, 1), 0.0001216042545112321),
                ((a, 0, 0, 1 - a), 0.0004704124198744411),
                ((0.5, 0, 0, 0.5), 0.0001767065925083475),
                ((b1, b1, 0, 1 - 2 * b1), 0.001974748586596177),
                ((b2, b2, 0, 1 - 2 * b2), 0.001192465311769701),
                ((1 / 3, 1 / 3, 0, 1 / 3), 0.001044697597634123),
                ((c1, c1, c1, 1 - 3 * c1), 0.008841425190569096),
                ((d, d, 0.5 - d, 0.5 - d), 0.006891012924401557),
                ((c2, c2, c2, 1 - 3 * c2), 0.007499563520517103),
                ((0.25, 0.25, 0.25, 0.25), 0.01057967149339721),
            ]
        else:
            raise ValueError("Degree not supported")

    else:
        raise ValueError("Dimension not supported")

    x = []
    w = []
    for barycentric, weight in orbits:
        points = simplex_barycentric_orbit(barycentric)
        x.extend(numpy.dot(points, T.vertices))
        w.extend([weight] * len(points))

    # Return scheme
    x = numpy.asarray(x)
    w = numpy.asarray(w)
    x, w = map_quadrature(x, w, T, ref_el)
    return QuadratureRule(ref_el, x, w)


def xg_scheme(ref_el, degree):
    """A (nearly) Gaussian simplicial quadrature with very few quadrature nodes,
    available for low-to-moderate orders.

    Raises `ValueError` if no quadrature rule for the requested parameters is available.

    See

        H. Xiao and Z. Gimbutas, "A numerical algorithm for the construction of
        efficient quadrature rules in two and higher dimensions," Computers &
        Mathematics with Applications, vol. 59, no. 2, pp. 663-676, 2010.
        http://dx.doi.org/10.1016/j.camwa.2009.10.027
    """
    dim = ref_el.get_spatial_dimension()
    if dim == 2:
        from FIAT.xg_quad_data import triangle_table as table
    elif dim == 3:
        from FIAT.xg_quad_data import tetrahedron_table as table
    else:
        raise ValueError(f"Xiao-Gambutas rule not availale for {dim} dimensions.")
    try:
        order_table = table[degree]
    except KeyError:
        raise ValueError(f"Xiao-Gambutas rule not availale for degree {degree}.")

    pts_ref = order_table["points"]
    wts_ref = order_table["weights"]
    Ref1 = symmetric_simplex(dim)
    pts, wts = map_quadrature(pts_ref, wts_ref, Ref1, ref_el)
    return QuadratureRule(ref_el, pts, wts)


def _triangle_scheme(ref_el, degree):
    """Return a quadrature scheme on a triangle of specified order. Falls
    back on canonical rule for higher orders."""
    if degree == 0 or degree == 1:
        # Scheme from Zienkiewicz and Taylor, 1 point, degree of precision 1
        x = numpy.array([[1.0/3.0, 1.0/3.0]])
        w = numpy.array([0.5])
    elif degree == 2:
        # Scheme from Strang and Fix, 3 points, degree of precision 2
        x = numpy.array([[1.0/6.0, 1.0/6.0],
                         [1.0/6.0, 2.0/3.0],
                         [2.0/3.0, 1.0/6.0]])
        w = numpy.zeros((3,), dtype=numpy.float64)
        w.fill(1.0/6.0)
    elif degree == 3:
        # Scheme from Strang and Fix, 6 points, degree of precision 3
        x = numpy.array([[0.659027622374092, 0.231933368553031],
                         [0.659027622374092, 0.109039009072877],
                         [0.231933368553031, 0.659027622374092],
                         [0.231933368553031, 0.109039009072877],
                         [0.109039009072877, 0.659027622374092],
                         [0.109039009072877, 0.231933368553031]])
        w = numpy.zeros((6,), dtype=numpy.float64)
        w.fill(1.0/12.0)
    else:
        try:
            # Get Xiao-Gambutas scheme
            return xg_scheme(ref_el, degree)
        except ValueError:
            # Get canonical scheme
            return _fiat_scheme(ref_el, degree)

    # Return scheme
    x, w = map_quadrature(x, w, ufc_simplex(2), ref_el)
    return QuadratureRule(ref_el, x, w)


def _tetrahedron_scheme(ref_el, degree):
    """Return a quadrature scheme on a tetrahedron of specified
    degree. Falls back on canonical rule for higher orders"""
    if degree == 0 or degree == 1:
        # Scheme from Zienkiewicz and Taylor, 1 point, degree of precision 1
        x = numpy.array([[1.0/4.0, 1.0/4.0, 1.0/4.0]])
        w = numpy.array([1.0/6.0])
    elif degree == 2:
        # Scheme from Zienkiewicz and Taylor, 4 points, degree of precision 2
        a, b = 0.585410196624969, 0.138196601125011
        x = numpy.array([[a, b, b],
                         [b, a, b],
                         [b, b, a],
                         [b, b, b]])
        w = numpy.zeros((4,), dtype=numpy.float64)
        w.fill(1.0/24.0)
    else:
        try:
            # Get Xiao-Gambutas scheme
            return xg_scheme(ref_el, degree)
        except ValueError:
            # Get canonical scheme
            return _fiat_scheme(ref_el, degree)

    # Return scheme
    x, w = map_quadrature(x, w, ufc_simplex(3), ref_el)
    return QuadratureRule(ref_el, x, w)
