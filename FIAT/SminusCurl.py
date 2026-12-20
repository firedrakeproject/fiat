from FIAT.reference_element import Cell
from FIAT.Sminus import TrimmedSerendipity


class TrimmedSerendipityCurl(TrimmedSerendipity):
    """H(curl) proxy for trimmed serendipity 1-forms (Gillette and Kloefkorn, (3.4) and (4.1))."""

    def __init__(self, ref_el: Cell, degree: int) -> None:
        super().__init__(ref_el, degree, mapping="covariant piola")
