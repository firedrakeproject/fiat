from FIAT.reference_element import Cell
from FIAT.Sminus import TrimmedSerendipity


class TrimmedSerendipityDiv(TrimmedSerendipity):
    """H(div) proxy for trimmed serendipity (Gillette and Kloefkorn, (3.4) and (4.1))."""

    def __init__(self, ref_el: Cell, degree: int) -> None:
        super().__init__(ref_el, degree, mapping="contravariant piola")
