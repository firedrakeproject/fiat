from itertools import combinations

import numpy as np

from FIAT.finite_element import CiarletElement
from FIAT.polynomial_set import PolynomialSet
from FIAT.reference_element import Cell
from FIAT.serendipity import SerendipityDualSet, SerendipityGradientSpace


def TrimmedSerendipityOneFormSpace(ref_el: Cell, degree: int, mapping: str) -> PolynomialSet:
    r"""Return the trimmed serendipity space :math:`\mathcal{S}_r^-\Lambda^1`.

    Parameters
    ----------
    ref_el : FIAT.reference_element.Cell
        Reference quadrilateral or hexahedron.
    degree : int
        Order :math:`r` of the space.
    mapping : str
        Piola mapping for the vector proxy.

    Returns
    -------
    FIAT.polynomial_set.PolynomialSet
        Trimmed 1-forms from Gillette and Kloefkorn, (3.4).
    """
    dim = ref_el.get_spatial_dimension()
    if mapping not in ("covariant piola", "contravariant piola"):
        raise ValueError(f"Unsupported mapping for trimmed serendipity 1-forms: {mapping}")
    if mapping == "contravariant piola" and dim != 2:
        raise ValueError("Trimmed serendipity face elements require a quadrilateral")

    gradients = SerendipityGradientSpace(ref_el, degree)
    cube = gradients.get_reference_element()
    expansion = gradients.get_expansion_set()
    total_degree = gradients.get_embedded_degree()
    axes = np.eye(dim)[:, :, None]
    P = np.eye(expansion.get_num_members(degree - 1), expansion.get_num_members(total_degree))
    basis = [axis * phi for axis in axes for phi in P]
    basis.extend(gradients.get_coeffs())

    # Add kappa H_{r-1} Lambda^2. Select the first active axis to remove
    # the kernel of kappa on each monomial.
    for alpha, X in expansion.coordinate_products(total_degree, degree - 1):
        for i, j in combinations(range(dim), 2):
            if not alpha[:i].any():
                basis.append(axes[j] * X[i] - axes[i] * X[j])

    # Add J_r Lambda^1 from 2-forms linear in the transverse coordinate.
    # For the three forms with product xyz, keep two independent images.
    if dim == 3:
        for alpha, X in expansion.coordinate_products(total_degree, degree):
            for i, j in combinations(range(dim), 2):
                if alpha[3-i-j] == 1 and (degree > 1 or i == 0):
                    basis.append(axes[j] * X[i] - axes[i] * X[j])

    coeffs = np.array(basis)
    if mapping == "contravariant piola":
        coeffs = np.stack((-coeffs[:, 1], coeffs[:, 0]), axis=1)
    return PolynomialSet(cube, degree, total_degree, expansion, coeffs)


class TrimmedSerendipityOneForm(CiarletElement):
    """Vector proxies for trimmed serendipity 1-forms on squares and cubes.

    See Gillette and Kloefkorn, *Trimmed serendipity finite element
    differential forms*, (3.4) and (4.1).
    """

    def __init__(self, ref_el: Cell, degree: int, mapping: str) -> None:
        poly_set = TrimmedSerendipityOneFormSpace(ref_el, degree, mapping)
        dual = SerendipityDualSet(ref_el, degree, mapping, trimmed=True)
        super().__init__(poly_set, dual, degree, formdegree=1, mapping=mapping,
                         ref_complex=ref_el)


class TrimmedSerendipityCurl(TrimmedSerendipityOneForm):
    """H(curl) proxy for trimmed serendipity 1-forms (Gillette and Kloefkorn, (3.4) and (4.1))."""

    def __init__(self, ref_el: Cell, degree: int) -> None:
        super().__init__(ref_el, degree, mapping="covariant piola")
