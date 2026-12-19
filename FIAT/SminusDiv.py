import numpy as np

from FIAT.expansions import HypercubeExpansionSet
from FIAT.finite_element import CiarletElement
from FIAT.polynomial_set import PolynomialSet
from FIAT.reference_element import Cell, flatten_reference_cube, is_hypercube
from FIAT.serendipity import SerendipityDualSet


def TrimmedSerendipityDivSpace(ref_el: Cell, degree: int) -> PolynomialSet:
    r"""Return the trimmed serendipity space :math:`\mathcal{S}_r^-\Lambda^{d-1}`.

    Parameters
    ----------
    ref_el : FIAT.reference_element.Cell
        Reference quadrilateral or hexahedron.
    degree : int
        Order :math:`r` of the space.

    Returns
    -------
    FIAT.polynomial_set.PolynomialSet
        Trimmed forms from Gillette and Kloefkorn, (3.4).
    """
    dim = ref_el.get_spatial_dimension()
    if degree < 1 or dim not in (2, 3) or not is_hypercube(ref_el):
        raise ValueError("Trimmed serendipity requires a quadrilateral or hexahedron and degree >= 1")

    cube = flatten_reference_cube(ref_el)
    expansion = HypercubeExpansionSet(cube)
    axes = np.eye(dim)[:, :, None]
    P = np.eye(expansion.get_num_members(degree - 1), expansion.get_num_members(degree))
    basis = [axis * phi for axis in axes for phi in P]

    # For q in H_{r-1}, kappa gives x q. If q is independent of x_i,
    # d kappa (e_i x_i q) = (r + dim - 1) e_i x_i q - x q.
    for alpha, X in expansion.coordinate_products(degree, degree - 1):
        for i, a in enumerate(alpha):
            if a == 0:
                basis.append(axes[i] * X[i])
        if alpha.any():
            basis.append(X)

    return PolynomialSet(cube, degree, degree, expansion, np.array(basis))


class TrimmedSerendipityDiv(CiarletElement):
    """H(div) proxy for trimmed serendipity (Gillette and Kloefkorn, (3.4) and (4.1))."""

    def __init__(self, ref_el: Cell, degree: int) -> None:
        poly_set = TrimmedSerendipityDivSpace(ref_el, degree)
        dim = ref_el.get_spatial_dimension()
        mapping = "contravariant piola"
        dual = SerendipityDualSet(ref_el, degree, mapping, trimmed=True)
        super().__init__(poly_set, dual, degree, formdegree=dim-1, mapping=mapping,
                         ref_complex=ref_el)
