# Copyright (C) 2022 Robert C. Kirby (Baylor University)
#
# This file is part of FIAT.
#
# FIAT is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# FIAT is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with FIAT. If not, see <http://www.gnu.org/licenses/>.

from FIAT import dual_set, finite_element
from FIAT.bernstein import bubble, polynomials
from FIAT.functional import (IntegralMomentOfDerivative,
                             PointDerivative, PointEvaluation)
from FIAT.quadrature import FacetQuadratureRule
from FIAT.quadrature_schemes import create_quadrature
from FIAT.polynomial_set import PolynomialSet, mis
from FIAT.reference_element import Cell
import numpy


def WuXuH3NCSpace(ref_el: Cell, robust: bool = False) -> PolynomialSet:
    """Constructs a basis for the the Wu Xu H^3 nonconforming spaces

    P^{(3,1)}(T) = P_3(T) + b_T P_1(T), if robust = False

    P^{(3,2)}(T) = P_3(T) + b_T P_1(T) + b_T^2 P_1(T), if robust = True

    where b_T is the standard cubic bubble."""
    sd = ref_el.get_spatial_dimension()
    assert sd == 2

    bT = bubble(sd, sd)
    bubbles = bT + bT**2 if robust else bT
    monomials = polynomials(sd, 3) + bubbles * polynomials(sd, 1)
    return monomials.span(ref_el)


class WuXuRobustH3NCDualSet(dual_set.DualSet):
    """Dual basis for WuXu H3 nonconforming element consisting of
    vertex values and gradients and first and second normals at edge midpoints."""

    def __init__(self, ref_el, degree):
        sd = ref_el.get_spatial_dimension()
        assert sd == 2
        top = ref_el.get_topology()
        entity_ids = {dim: {entity: [] for entity in top[dim]} for dim in top}
        nodes = []

        # jet at each vertex
        verts = ref_el.get_vertices()
        for v in sorted(top[0]):
            cur = len(nodes)
            nodes.append(PointEvaluation(ref_el, verts[v]))
            nodes.extend(PointDerivative(ref_el, verts[v], alpha) for alpha in mis(sd, 1))
            entity_ids[0][v].extend(range(cur, len(nodes)))

        # average of first and second normal derivative along each edge
        Q_ref = create_quadrature(ref_el.construct_subelement(1), degree-1)
        f = numpy.ones(Q_ref.get_weights().shape)
        for e in sorted(top[1]):
            n = ref_el.compute_normal(e)
            Q = FacetQuadratureRule(ref_el, 1, e, Q_ref, avg=True)
            cur = len(nodes)
            nodes.append(IntegralMomentOfDerivative(ref_el, Q, f, n))
            nodes.append(IntegralMomentOfDerivative(ref_el, Q, f, n, n))
            entity_ids[1][e].extend(range(cur, len(nodes)))

        super().__init__(nodes, ref_el, entity_ids)


class WuXuH3NCDualSet(dual_set.DualSet):
    """Dual basis for WuXu H3 nonconforming element consisting of
    vertex values and gradients and second normals at edge midpoints."""

    def __init__(self, ref_el, degree):
        sd = ref_el.get_spatial_dimension()
        assert sd == 2
        top = ref_el.get_topology()
        entity_ids = {dim: {entity: [] for entity in top[dim]} for dim in top}
        nodes = []

        # jet at each vertex
        verts = ref_el.get_vertices()
        for v in sorted(top[0]):
            cur = len(nodes)
            nodes.append(PointEvaluation(ref_el, verts[v]))
            nodes.extend(PointDerivative(ref_el, verts[v], alpha) for alpha in mis(sd, 1))
            entity_ids[0][v].extend(range(cur, len(nodes)))

        # average of second normal derivative along each edge
        Q_ref = create_quadrature(ref_el.construct_subelement(1), degree-2)
        f = numpy.ones(Q_ref.get_weights().shape)
        for e in sorted(top[1]):
            n = ref_el.compute_normal(e)
            Q = FacetQuadratureRule(ref_el, 1, e, Q_ref, avg=True)
            cur = len(nodes)
            nodes.append(IntegralMomentOfDerivative(ref_el, Q, f, n, n))
            entity_ids[1][e].extend(range(cur, len(nodes)))

        super().__init__(nodes, ref_el, entity_ids)


class WuXuRobustH3NC(finite_element.CiarletElement):
    """The Wu-Xu robust H3 nonconforming finite element"""
    def __init__(self, ref_el, degree=7):
        poly_set = WuXuH3NCSpace(ref_el, robust=True)
        assert degree == poly_set.degree
        dual = WuXuRobustH3NCDualSet(ref_el, degree)
        super().__init__(poly_set, dual, degree)


class WuXuH3NC(finite_element.CiarletElement):
    """The Wu-Xu H3 nonconforming finite element"""
    def __init__(self, ref_el, degree=4):
        poly_set = WuXuH3NCSpace(ref_el)
        assert degree == poly_set.degree
        dual = WuXuH3NCDualSet(ref_el, degree)
        super().__init__(poly_set, dual, degree)
