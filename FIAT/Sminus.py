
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

from sympy import Array

from FIAT.SminusCurl import TrimmedSerendipity, TrimmedSerendipityCurl


class TrimmedSerendipityEdge(TrimmedSerendipityCurl):
    pass


class TrimmedSerendipityFace(TrimmedSerendipity):
    def __init__(self, ref_el, degree):
        if ref_el.get_spatial_dimension() != 2:
            raise ValueError("Trimmed serendipity face elements require a quadrilateral")
        super().__init__(ref_el, degree, mapping="contravariant piola")

        # Rotate the edge basis to obtain the face basis.
        self.basis[0, 0] = Array([(-v, u) for u, v in self.basis[0, 0]])
