# Copyright (C) 2020 Robert C. Kirby (Baylor University)
#
# contributions by Keith Roberts (University of São Paulo)
# and Alexandre Olender (University of São Paulo)
#
# This file is part of FIAT (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
from FIAT import finite_element, functional, dual_set
from FIAT.bernstein import BernsteinExpansionSet
from FIAT.check_format_variant import parse_lagrange_variant
from FIAT.polynomial_set import PolynomialSet, spanning_basis
from FIAT.quadrature_schemes import simplex_barycentric_orbit, create_quadrature
from FIAT.reference_element import (LINE, TRIANGLE, TETRAHEDRON, SimplicialComplex,
                                    multiindex_equal)
from collections.abc import Sequence
import math
import numpy


# Enrichment of P_p for each (spatial dimension, degree), written as
# representative barycentric exponents as in the tables of the references.
# Intervals and degree 1 need no enrichment.
KMV_ENRICHMENT = {
    # Chin-Joe-Kong, Mulder and Van Veldhuizen; Mulder
    (2, 2): [(1, 1, 1)],
    (2, 3): [(2, 1, 1)],
    (2, 4): [(2, 1, 1), (2, 2, 1)],
    (2, 5): [(5, 1, 1), (4, 2, 1), (3, 3, 1), (3, 2, 2)],
    (2, 6): [(6, 1, 1), (5, 2, 1), (4, 3, 1), (4, 2, 2), (3, 3, 2)],
    # Geevers, Mulder and Van der Vegt, Tables 1, 2 and 3
    (3, 2): [(1, 1, 1, 0), (1, 1, 1, 1)],
    (3, 3): [(2, 1, 1, 0), (2, 1, 1, 1)],
    (3, 4): [(2, 1, 1, 0), (2, 2, 1, 0), (2, 2, 2, 0),
             (2, 1, 1, 1), (2, 2, 1, 1), (2, 2, 2, 1), (2, 2, 2, 2)],
}


def barycentric_monomial_span(ref_el, exponents: Sequence[Sequence[int]]) -> PolynomialSet:
    r"""Return the span of symmetric orbits of barycentric monomials.

    Each exponent tuple :math:`\alpha` stands for the monomial
    :math:`\prod_i \lambda_i^{\alpha_i}` in the barycentric coordinates
    :math:`\lambda_i` of a simplex. The returned set spans these monomials
    together with all their images under the simplex symmetries, which
    permute the barycentric coordinates.

    On a simplicial complex, such as a split simplex, a monomial is
    associated with the entity spanned by the vertices with a positive
    exponent. It is the monomial in the local barycentric coordinates on
    every cell containing that entity and vanishes on the other cells, so
    the span is continuous across the complex.

    Parameters
    ----------
    ref_el : FIAT.reference_element.SimplicialComplex
        The reference simplex or simplicial complex.
    exponents : Sequence[Sequence[int]]
        Representative exponent tuples, each with one non-negative integer
        entry per vertex of a cell of ``ref_el``.

    Returns
    -------
    PolynomialSet
        A basis for the span of the orbits, expanded in the Bernstein
        polynomials whose degree is the highest monomial degree.

    Raises
    ------
    ValueError
        If ``ref_el`` is not a simplicial complex, if no exponents are given,
        or if an exponent tuple has the wrong length or an entry that is not
        a non-negative integer.

    Notes
    -----
    The Bernstein polynomials of degree :math:`k` are
    :math:`B_\gamma = \frac{k!}{\gamma!} \lambda^\gamma` with
    :math:`|\gamma| = k`. A monomial of lower degree is first raised to
    degree :math:`k` using :math:`\sum_i \lambda_i = 1`:

    .. math::

        \lambda^\alpha = \sum_{|\beta| = k - |\alpha|}
        \frac{(k - |\alpha|)!}{\beta!} \lambda^{\alpha + \beta},

    so the expansion coefficients are exact.
    """
    if not isinstance(ref_el, SimplicialComplex):
        raise ValueError("Barycentric monomials are only defined on simplicial complexes.")

    spatial_dimension = ref_el.get_spatial_dimension()
    topology = ref_el.get_topology()
    cells = topology[spatial_dimension]

    if not exponents:
        raise ValueError("At least one exponent tuple is required.")

    for representative_exponents in exponents:
        if len(representative_exponents) != spatial_dimension + 1:
            raise ValueError(
                f"Exponent tuples must have {spatial_dimension + 1} entries."
            )
        if any(not isinstance(a, (int, numpy.integer)) or a < 0 for a in representative_exponents):
            raise ValueError("Exponent entries must be non-negative integers.")

    degree = max(sum(representative_exponents) for representative_exponents in exponents)

    def multifactorial(alpha):
        return math.prod(math.factorial(a) for a in alpha)

    bernstein_indices = {
        multiindex: index
        for index, multiindex in enumerate(
            multiindex_equal(spatial_dimension + 1, degree)
        )
    }

    bernstein_factorials = {
        multiindex: multifactorial(multiindex)
        for multiindex in bernstein_indices
    }

    def bernstein_coefficients(alpha):
        """Coefficients of a cell-local monomial in the degree-k Bernstein basis."""
        coefficients = numpy.zeros(len(bernstein_indices))
        degree_elevation = degree - sum(alpha)

        for beta in multiindex_equal(spatial_dimension + 1, degree_elevation):
            bernstein_multiindex = tuple(
                a + b for a, b in zip(alpha, beta)
            )
            coefficients[bernstein_indices[bernstein_multiindex]] += (
                math.factorial(degree_elevation)
                * bernstein_factorials[bernstein_multiindex]
                / (multifactorial(beta) * math.factorial(degree))
            )
        return coefficients

    rows = []
    for representative_exponents in exponents:
        entity_exponents = tuple(a for a in representative_exponents if a > 0)
        entity_dimension = len(entity_exponents) - 1
        # A constant monomial is supported on every cell
        entities = topology[entity_dimension].values() if entity_dimension >= 0 else [()]

        for entity_vertices in entities:
            for exponents_on_entity in simplex_barycentric_orbit(entity_exponents):
                coeffs = numpy.zeros((len(cells), len(bernstein_indices)))

                for cell, cell_vertices in cells.items():
                    if not set(entity_vertices).issubset(cell_vertices):
                        continue
                    alpha = [0] * (spatial_dimension + 1)
                    for vertex, exponent in zip(entity_vertices, exponents_on_entity):
                        alpha[cell_vertices.index(vertex)] = exponent
                    coeffs[cell] = bernstein_coefficients(alpha)

                rows.append(coeffs.reshape(-1))

    coeffs = numpy.array(rows)
    coeffs /= numpy.linalg.norm(coeffs, axis=1)[:, None]

    return PolynomialSet(
        ref_el,
        degree,
        degree,
        BernsteinExpansionSet(ref_el),
        spanning_basis(coeffs),
    )


def KongMulderVeldhuizenSpace(ref_el, degree: int) -> PolynomialSet:
    spatial_dimension = ref_el.get_spatial_dimension()
    complete_degree = sorted({
        tuple(sorted(alpha, reverse=True))
        for alpha in multiindex_equal(spatial_dimension + 1, degree)
    })

    enrichment = []
    if spatial_dimension > 1 and degree > 1:
        try:
            enrichment = KMV_ENRICHMENT[spatial_dimension, degree]
        except KeyError:
            raise ValueError(
                f"KMV degree {degree} is not available in {spatial_dimension} dimensions."
            )

    return barycentric_monomial_span(ref_el, complete_degree + enrichment)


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
