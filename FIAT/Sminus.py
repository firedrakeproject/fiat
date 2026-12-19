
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

from FIAT.SminusCurl import TrimmedSerendipityOneForm
from FIAT.reference_element import Cell


class TrimmedSerendipityEdge(TrimmedSerendipityOneForm):
    """H(curl) proxy for trimmed serendipity 1-forms (Gillette, Kloefkorn and Sanders, Tables 3.1 and 3.2)."""

    def __init__(self, ref_el: Cell, degree: int) -> None:
        super().__init__(ref_el, degree, mapping="covariant piola")


class TrimmedSerendipityFace(TrimmedSerendipityOneForm):
    """H(div) proxy for trimmed serendipity 1-forms on squares (Gillette, Kloefkorn and Sanders, Table 3.1)."""

    def __init__(self, ref_el: Cell, degree: int) -> None:
        super().__init__(ref_el, degree, mapping="contravariant piola")
