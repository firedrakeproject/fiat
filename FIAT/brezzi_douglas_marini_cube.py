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

from math import comb

import numpy as np

from FIAT.expansions import HypercubeExpansionSet
from FIAT.finite_element import CiarletElement
from FIAT.polynomial_set import PolynomialSet
from FIAT.reference_element import Cell, flatten_reference_cube, is_hypercube
from FIAT.serendipity import SerendipityDualSet, serendipity_factors


def bdmce_face_basis(degree: int, P: np.ndarray, B: np.ndarray) -> list[np.ndarray]:
    """Return the interior 1-forms of rectangular BDM.

    Parameters
    ----------
    degree : int
        BDM order.
    P, B : numpy.ndarray
        Legendre and bubble factors from :func:`serendipity_factors`.

    Returns
    -------
    list of numpy.ndarray
        Coefficients of the face basis in BDM order.
    """
    axes = np.eye(2)[:, :, None]
    basis = []
    for r in range(degree-1):
        for a in range(r+1):
            basis.append(axes[1] * B[0, a] * P[1, r-a])
            basis.append(axes[0] * P[0, r-a] * B[1, a])
    return basis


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
        Polynomial basis in entity order.
    """
    if degree < 1 or ref_el.get_spatial_dimension() != 2 or not is_hypercube(ref_el):
        raise ValueError("BDMC elements require a quadrilateral and degree >= 1")
    cube = flatten_reference_cube(ref_el)
    expansion = HypercubeExpansionSet(cube)
    total_degree = degree + 1
    P, B, H = serendipity_factors(expansion, total_degree)
    axes = np.eye(2)[:, :, None]
    basis = []

    # Cancel the leading term of the curl on each highest-order edge mode.
    c = comb(2*degree, degree) / ((degree+1) * comb(2*degree-2, degree-1))
    for i, j in ((1, 0), (0, 1)):
        for side, hat in enumerate(H[j]):
            basis.extend(-axes[i] * phi * hat for phi in P[i, :degree+1])
            basis[-1] += (2*side-1) * c * axes[j] * B[i, degree-1] * P[j, 0]

    basis.extend(bdmce_face_basis(degree, P, B))

    coeffs = np.array(basis)
    if mapping == "contravariant piola":
        coeffs = np.stack((-coeffs[:, 1], coeffs[:, 0]), axis=1)
    return PolynomialSet(cube, degree, total_degree, expansion, coeffs)


class BrezziDouglasMariniCube(CiarletElement):
    """Rectangular BDM elements (Arnold and Awanou, *Finite element differential forms on cubical meshes*, (21))."""

    def __init__(self, ref_el: Cell, degree: int, mapping: str) -> None:
        poly_set = BrezziDouglasMariniCubeSpace(ref_el, degree, mapping)
        dual = SerendipityDualSet(ref_el, degree, mapping, trimmed=False)
        super().__init__(poly_set, dual, degree, formdegree=1, mapping=mapping,
                         ref_complex=ref_el, recombine_dual=True)


class BrezziDouglasMariniCubeEdge(BrezziDouglasMariniCube):
    """H(curl) proxy for rectangular BDM (Arnold and Awanou, (21))."""

    def __init__(self, ref_el: Cell, degree: int) -> None:
        super().__init__(ref_el, degree, mapping="covariant piola")


class BrezziDouglasMariniCubeFace(BrezziDouglasMariniCube):
    """H(div) proxy for rectangular BDM (Arnold and Awanou, (21))."""

    def __init__(self, ref_el: Cell, degree: int) -> None:
        super().__init__(ref_el, degree, mapping="contravariant piola")
