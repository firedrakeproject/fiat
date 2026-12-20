# Copyright (C) 2019 Cyrus Cheng (Imperial College London)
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
#
# Modified by David A. Ham (david.ham@imperial.ac.uk), 2019
# Modified by Thomas Bendall (thomas.bendall@metoffice.gov.uk) 2021

from FIAT.finite_element import CiarletElement
from FIAT.polynomial_set import HypercubePolynomialSet, grad, koszul, polynomial_set_union_normalized, rotate
from FIAT.reference_element import Cell
from FIAT.serendipity import SerendipityDualSet, SerendipityPolynomialSet


class BrezziDouglasMariniCube(CiarletElement):
    """Rectangular BDM elements (Arnold and Awanou, *Finite element differential forms on cubical meshes*, (21))."""

    def __init__(self, ref_el: Cell, degree: int, mapping: str) -> None:
        if degree < 1 or ref_el.get_spatial_dimension() != 2:
            raise ValueError("BDMC elements require a quadrilateral and degree >= 1")
        S = SerendipityPolynomialSet(ref_el, degree + 1)
        P = HypercubePolynomialSet(ref_el, degree - 1)
        poly_set = polynomial_set_union_normalized(grad(S), koszul(P))
        if mapping == "contravariant piola":
            poly_set = rotate(poly_set)
        dual = SerendipityDualSet(ref_el, degree, mapping, trimmed=False)
        super().__init__(poly_set, dual, degree, formdegree=1, mapping=mapping,
                         ref_complex=ref_el)


class BrezziDouglasMariniCubeEdge(BrezziDouglasMariniCube):
    """H(curl) proxy for rectangular BDM (Arnold and Awanou, (21))."""

    def __init__(self, ref_el: Cell, degree: int) -> None:
        super().__init__(ref_el, degree, mapping="covariant piola")


class BrezziDouglasMariniCubeFace(BrezziDouglasMariniCube):
    """H(div) proxy for rectangular BDM (Arnold and Awanou, (21))."""

    def __init__(self, ref_el: Cell, degree: int) -> None:
        super().__init__(ref_el, degree, mapping="contravariant piola")
