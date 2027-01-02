# Copyright (C) 2008 Robert C. Kirby (Texas Tech University)
# Modified by Andrew T. T. McRae (Imperial College London)
#
# This file is part of FIAT (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from FIAT import (polynomial_set, dual_set,
                  finite_element, functional, macro)
from FIAT.reference_element import Simplex
import numpy
from FIAT.check_format_variant import check_format_variant, parse_quadrature_scheme
from FIAT.quadrature import FacetQuadratureRule


def NedelecSpace(ref_el: Simplex, degree: int) -> polynomial_set.PolynomialSet:
    """Construct the first-kind Nédélec space on a simplex.

    Parameters
    ----------
    ref_el : FIAT.reference_element.Simplex
        Reference triangle or tetrahedron.
    degree : int
        Order of the element.

    Returns
    -------
    FIAT.polynomial_set.PolynomialSet
        Gradients of scalar polynomials plus Koszul images of 2-forms.
    """
    sd = ref_el.get_spatial_dimension()
    if not ref_el.is_simplex() or sd not in (2, 3) or degree < 1:
        raise ValueError("Nédélec elements require a triangle or tetrahedron and degree >= 1")
    P = polynomial_set.ONPolynomialSet(ref_el, degree)
    Q = polynomial_set.ONPolynomialSet(ref_el, degree - 1, shape=() if sd == 2 else (sd,))
    return polynomial_set.grad(P) + polynomial_set.koszul(Q)


class NedelecDual(dual_set.DualSet):
    """Dual basis for first-kind Nedelec."""

    def __init__(self, ref_el, degree, variant, interpolant_deg, quad_scheme):
        nodes = []
        sd = ref_el.get_spatial_dimension()
        top = ref_el.get_topology()

        entity_ids = {}
        # set to empty
        for dim in top:
            entity_ids[dim] = {}
            for entity in top[dim]:
                entity_ids[dim][entity] = []

        if variant == "integral":
            # edge nodes are \int_F v\cdot t p ds where p \in P_{q-1}(edge)
            # degree is q - 1

            # face nodes are \int_F v\cdot p dA where p \in P_{q-2}(f)^3 with p \cdot n = 0 (cmp. Monk)
            # these are equivalent to dofs from Fenics book defined by
            # \int_F v\times n \cdot p ds where p \in P_{q-2}(f)^2
            for dim in range(1, sd):
                phi_deg = degree - dim
                if phi_deg >= 0:
                    facet = ref_el.construct_subelement(dim)
                    Q_ref = parse_quadrature_scheme(facet, interpolant_deg + phi_deg, quad_scheme)
                    Pqmd = polynomial_set.ONPolynomialSet(facet, phi_deg, (dim,), scale=1)
                    Phis = Pqmd.tabulate(Q_ref.get_points())[(0,) * dim]
                    Phis = numpy.transpose(Phis, (0, 2, 1))

                    for entity in top[dim]:
                        cur = len(nodes)
                        Q = FacetQuadratureRule(ref_el, dim, entity, Q_ref, avg=True)
                        R = numpy.array(ref_el.compute_tangents(dim, entity))
                        phis = numpy.dot(Phis, R)
                        phis = numpy.transpose(phis, (0, 2, 1))
                        nodes.extend(functional.FrobeniusIntegralMoment(ref_el, Q, phi)
                                     for phi in phis)
                        entity_ids[dim][entity] = list(range(cur, len(nodes)))

        elif variant == "point":
            for i in top[1]:
                cur = len(nodes)
                # points to specify P_k on each edge
                pts_cur = ref_el.make_points(1, i, degree + 1)
                nodes.extend(functional.PointEdgeTangentEvaluation(ref_el, i, pt)
                             for pt in pts_cur)
                entity_ids[1][i] = list(range(cur, len(nodes)))

            if sd > 2 and degree > 1:  # face tangents
                for i in top[2]:  # loop over faces
                    cur = len(nodes)
                    pts_cur = ref_el.make_points(2, i, degree + 1)
                    nodes.extend(functional.PointFaceTangentEvaluation(ref_el, i, k, pt)
                                 for k in range(2)  # loop over tangents
                                 for pt in pts_cur  # loop over points
                                 )
                    entity_ids[2][i] = list(range(cur, len(nodes)))

        # internal nodes. These are \int_T v \cdot p dx where p \in P_{q-d}^3(T)
        phi_deg = degree - sd
        if phi_deg >= 0:
            if interpolant_deg is None:
                interpolant_deg = degree

            cell = ref_el.construct_subelement(sd)
            Q_ref = parse_quadrature_scheme(cell, interpolant_deg + phi_deg, quad_scheme)
            Pqmd = polynomial_set.ONPolynomialSet(cell, phi_deg, scale=1)
            Phis = Pqmd.tabulate(Q_ref.get_points())[(0,) * sd]

            for entity in top[sd]:
                Q = FacetQuadratureRule(ref_el, sd, entity, Q_ref)
                cur = len(nodes)
                nodes.extend(functional.IntegralMoment(ref_el, Q, phi, (d,), (sd,))
                             for d in range(sd)
                             for phi in Phis)
                entity_ids[sd][entity] = list(range(cur, len(nodes)))

        super().__init__(nodes, ref_el, entity_ids)


class Nedelec(finite_element.CiarletElement):
    """
    Nedelec finite element

    :arg ref_el: The reference element.
    :arg degree: The degree.
    :arg variant: optional variant specifying the types of nodes.

    variant can be chosen from ["point", "integral", "integral(q)"]
    "point" -> dofs are evaluated by point evaluation. Note that this variant
    has suboptimal convergence order in the H(curl)-norm
    "integral" -> dofs are evaluated by quadrature rules with the minimum
    degree required for unisolvence.
    "integral(q)" -> dofs are evaluated by quadrature rules with the minimum
    degree required for unisolvence plus q. You might want to choose a high
    quadrature degree to make sure that expressions will be interpolated
    exactly. This is important when you want to have (nearly) curl-preserving
    interpolation.
    """

    def __init__(self, ref_el, degree, variant=None, quad_scheme=None):
        splitting, variant, interpolant_deg = check_format_variant(variant, degree)
        if splitting is not None:
            ref_el = splitting(ref_el)

        if ref_el.is_macrocell():
            base_element = type(self)(ref_el.get_parent(), degree)
            poly_set = macro.MacroPolynomialSet(ref_el, base_element)
        else:
            poly_set = NedelecSpace(ref_el, degree)
        dual = NedelecDual(ref_el, degree, variant, interpolant_deg, quad_scheme)
        formdegree = 1  # 1-form
        super().__init__(poly_set, dual, degree, formdegree, mapping="covariant piola")


def contravariant_piola_dual(J, values, avg=False):
    r"""Map test functions so their moments commute with contravariant Piola.

    With quadrature weights scaled by :math:`|\det J|`, the factor is
    :math:`\operatorname{sign}(\det J)J^{-T}`. With averaged weights, the
    factor is :math:`\det J J^{-T}`.

    :arg J: Square Jacobian mapping reference to physical coordinates.
    :arg values: Reference test functions, shaped ``(nbasis, dim, npoints)``.
    :arg avg: Whether the quadrature weights omit the Jacobian measure.
    """
    detJ = numpy.linalg.det(J)
    scale = detJ if avg else numpy.sign(detJ)
    transform = scale * numpy.linalg.inv(J).T
    return numpy.einsum("ij,bjq->biq", transform, values)
