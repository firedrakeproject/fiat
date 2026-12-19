from itertools import combinations

import numpy as np

from FIAT.expansions import HypercubeExpansionSet
from FIAT.finite_element import CiarletElement
from FIAT.polynomial_set import PolynomialSet, mis
from FIAT.reference_element import Cell, flatten_reference_cube, is_hypercube, lattice_iter
from FIAT.serendipity import SerendipityDualSet, serendipity_factors
from FIAT.SminusCurl import trimmed_edges, trimmed_face
from FIAT.brezzi_douglas_marini_cube import bdmce_face_basis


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
        Polynomial basis in entity order.
    """
    dim = ref_el.get_spatial_dimension()
    if degree < 1 or dim not in (2, 3) or not is_hypercube(ref_el):
        raise ValueError("Trimmed serendipity requires a quadrilateral or hexahedron and degree >= 1")

    cube = flatten_reference_cube(ref_el)
    expansion = HypercubeExpansionSet(cube)
    P, B, H = serendipity_factors(expansion, degree)
    if dim == 2:
        # Rotate the 1-forms with the interior functions in BDM order.
        basis = trimmed_edges(degree, P, H)
        basis.extend(bdmce_face_basis(degree-1, P, B))
        basis.extend(trimmed_face(degree, P, B, 0, 1))
        coeffs = np.array(basis)
        coeffs = np.stack((-coeffs[:, 1], coeffs[:, 0]), axis=1)
    else:
        axes = np.eye(dim)[:, :, None]
        basis = []
        for i in range(dim):
            j, k = [a for a in range(dim) if a != i]
            for hat in H[i]:
                basis.extend((-1)**(i+1) * axes[i] * hat * P[j, a] * P[k, b]
                             for a, b in lattice_iter(0, degree, 2))

        def bubble(i: int, alpha: tuple[int, ...]) -> np.ndarray:
            """Return a bubble in direction i with Legendre degrees alpha."""
            return axes[i] * np.prod([(B if j == i else P)[j, a]
                                      for j, a in enumerate(alpha)], axis=0)

        m = degree - 2
        for r in range(m):
            for alpha in reversed(mis(dim, r)):
                basis.extend(-bubble(i, alpha) for i in reversed(range(dim)))

        # Group the top-order bubbles by the support of the monomial.
        unit = np.eye(dim, dtype=int)
        if m >= 0:
            basis.extend(bubble(i, m*unit[i]) for i in reversed(range(dim)))
        for i, j in combinations(range(dim), 2):
            for a in range(1, m+1):
                alpha = (m-a)*unit[i] + a*unit[j]
                basis.append(bubble(i, alpha) + bubble(j, alpha + unit[i] - unit[j]))
        for b in range(1, m):
            for c in range(1, m-b+1):
                a = m - b - c
                basis.append(-bubble(0, (a, b, c)) + bubble(1, (a+1, b-1, c))
                             - bubble(2, (a+1, b, c-1)))
        coeffs = np.array(basis)

    return PolynomialSet(cube, degree, degree, expansion, coeffs)


class TrimmedSerendipityDiv(CiarletElement):
    """H(div) proxy for trimmed serendipity (Gillette, Kloefkorn and Sanders, Tables 3.1 and 3.2)."""

    def __init__(self, ref_el: Cell, degree: int) -> None:
        poly_set = TrimmedSerendipityDivSpace(ref_el, degree)
        dim = ref_el.get_spatial_dimension()
        mapping = "contravariant piola"
        dual = SerendipityDualSet(ref_el, degree, mapping, trimmed=True)
        super().__init__(poly_set, dual, degree, formdegree=dim-1, mapping=mapping,
                         ref_complex=ref_el, recombine_dual=True)
