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

import numpy as np

from FIAT.finite_element import CiarletElement
from FIAT.polynomial_set import HypercubePolynomialSet, PolynomialSet, grad, koszul, polynomial_set_union_normalized, rotate
from FIAT.reference_element import Cell, flatten_reference_cube, is_hypercube, multiindex_equal
from FIAT.serendipity import SerendipityDualSet, SerendipityPolynomialSet


class TrimmedSerendipity(CiarletElement):
    r"""Trimmed serendipity forms :math:`\mathcal{S}_r^-\Lambda^k` on squares and cubes.

    See Gillette and Kloefkorn, *Trimmed serendipity finite element
    differential forms*, (3.4) and (4.1).
    """

    def __init__(self, ref_el: Cell, degree: int, mapping: str) -> None:
        dim = ref_el.get_spatial_dimension()
        if degree < 1 or dim not in (2, 3) or not is_hypercube(ref_el):
            raise ValueError("Trimmed serendipity requires a quadrilateral or hexahedron and degree >= 1")
        if mapping not in ("covariant piola", "contravariant piola"):
            raise ValueError(f"Unsupported mapping for trimmed serendipity: {mapping}")
        hdiv = mapping == "contravariant piola"
        k = dim - 1 if hdiv else 1
        cube = flatten_reference_cube(ref_el)
        P = HypercubePolynomialSet(cube, degree - 1)
        # Form A = P_{r-1} Lambda^2 + H_{r,1} Lambda^2. In three dimensions,
        # enrich component i by x_i times transverse polynomials of degree r-1.
        A = P
        if dim == 3:
            powers = np.array([a for n in range(degree + 1) for a in multiindex_equal(dim, n)])
            i, j = np.nonzero((powers.sum(axis=1) < degree) | (powers.T == 1))
            coeffs = np.zeros((len(i), dim, len(powers)))
            coeffs[np.arange(len(i)), i, j] = 1
            A = PolynomialSet(cube, degree - 1, degree, P.get_expansion_set(), coeffs)

        if k == 1:
            S = SerendipityPolynomialSet(cube, degree)
            poly_set = polynomial_set_union_normalized(grad(S), koszul(A))
            if hdiv:
                poly_set = rotate(poly_set)
        else:
            poly_set = polynomial_set_union_normalized(A, koszul(P))
        dual = SerendipityDualSet(ref_el, degree, mapping, trimmed=True)
        super().__init__(poly_set, dual, degree, formdegree=k, mapping=mapping, ref_complex=ref_el)


class TrimmedSerendipityEdge(TrimmedSerendipity):
    """H(curl) proxy for trimmed serendipity 1-forms (Gillette and Kloefkorn, (3.4) and (4.1))."""

    def __init__(self, ref_el: Cell, degree: int) -> None:
        super().__init__(ref_el, degree, mapping="covariant piola")


class TrimmedSerendipityFace(TrimmedSerendipity):
    """H(div) proxy for trimmed serendipity 1-forms on squares (Gillette and Kloefkorn, (3.4) and (4.1))."""

    def __init__(self, ref_el: Cell, degree: int) -> None:
        if ref_el.get_spatial_dimension() != 2:
            raise ValueError("Trimmed serendipity face elements require a quadrilateral")
        super().__init__(ref_el, degree, mapping="contravariant piola")
