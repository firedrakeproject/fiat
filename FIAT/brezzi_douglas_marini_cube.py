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

import numpy as np

from FIAT.finite_element import CiarletElement
from FIAT.polynomial_set import PolynomialSet
from FIAT.reference_element import Cell
from FIAT.serendipity import SerendipityDualSet, SerendipityGradientSpace


def BrezziDouglasMariniCubeSpace(ref_el: Cell, degree: int, mapping: str) -> PolynomialSet:
    r"""Return the rectangular BDM space :math:`\mathcal{S}_r\Lambda^1`.

    Parameters
    ----------
    ref_el : FIAT.reference_element.Cell
        Reference quadrilateral.
    degree : int
        Order :math:`r` of the space.
    mapping : str
        Piola mapping for the vector proxy.

    Returns
    -------
    FIAT.polynomial_set.PolynomialSet
        Vector polynomials of degree :math:`r` plus :math:`d\mathcal{J}_{r+1}\Lambda^0`.
    """
    if degree < 1 or ref_el.get_spatial_dimension() != 2:
        raise ValueError("BDMC elements require a quadrilateral and degree >= 1")
    gradients = SerendipityGradientSpace(ref_el, degree + 1)
    cube = gradients.get_reference_element()
    expansion = gradients.get_expansion_set()
    axes = np.eye(2)[:, :, None]
    P = np.eye(expansion.get_num_members(degree), expansion.get_num_members(gradients.get_embedded_degree()))
    basis = [axis * phi for axis in axes for phi in P]
    coeffs = np.concatenate((basis, gradients.get_coeffs()))
    if mapping == "contravariant piola":
        coeffs = np.stack((-coeffs[:, 1], coeffs[:, 0]), axis=1)
    return PolynomialSet(cube, degree, gradients.get_embedded_degree(), expansion, coeffs)


class BrezziDouglasMariniCube(CiarletElement):
    """Rectangular BDM elements (Arnold and Awanou, *Finite element differential forms on cubical meshes*, (21))."""

    def __init__(self, ref_el: Cell, degree: int, mapping: str) -> None:
        poly_set = BrezziDouglasMariniCubeSpace(ref_el, degree, mapping)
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
