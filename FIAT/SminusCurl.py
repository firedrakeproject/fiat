from itertools import combinations, product

import numpy as np

from FIAT.expansions import HypercubeExpansionSet
from FIAT.finite_element import CiarletElement
from FIAT.polynomial_set import PolynomialSet, mis
from FIAT.reference_element import Cell, flatten_reference_cube, is_hypercube
from FIAT.serendipity import SerendipityDualSet, serendipity_factors


def trimmed_edges(degree: int, P: np.ndarray, H: np.ndarray) -> list[np.ndarray]:
    """Extend the edge polynomials by the transverse vertex functions.

    Parameters
    ----------
    degree : int
        Order of the trimmed serendipity space.
    P, H : numpy.ndarray
        Legendre and vertex factors from :func:`serendipity_factors`.

    Returns
    -------
    list of numpy.ndarray
        Coefficients of the edge 1-forms in entity order.
    """
    dim = len(P)
    axes = np.eye(dim)[:, :, None]
    basis = []
    for i in reversed(range(dim)):
        transverse = [H[j] for j in range(dim) if j != i]
        for hats in product(*transverse):
            extension = (-1)**(dim - 1) * np.prod(hats, axis=0)
            basis.extend(axes[i] * extension * phi for phi in P[i, :degree])
    return basis


def trimmed_face(degree: int, P: np.ndarray, B: np.ndarray, i: int, j: int) -> list[np.ndarray]:
    r"""Return the additional face functions :math:`\tilde F_r\Lambda^1`.

    Parameters
    ----------
    degree : int
        Order of the trimmed serendipity space.
    P, B : numpy.ndarray
        Legendre and bubble factors from :func:`serendipity_factors`.
    i, j : int
        Coordinate axes of the face.

    Returns
    -------
    list of numpy.ndarray
        Coefficients of the tangential 1-forms.
    """
    m = degree - 2
    if m < 0:
        return []
    axes = np.eye(len(P))[:, :, None]
    u, v = axes[i], axes[j]
    basis = [u * P[i, 0] * B[j, m], v * B[i, m] * P[j, 0]]
    basis.extend(u * P[i, a] * B[j, m-a] - v * B[i, a-1] * P[j, m-a+1]
                 for a in range(1, m+1))
    return basis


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
        Polynomial basis in entity order.
    """
    dim = ref_el.get_spatial_dimension()
    if degree < 1 or dim not in (2, 3) or not is_hypercube(ref_el):
        raise ValueError("Trimmed serendipity requires a quadrilateral or hexahedron and degree >= 1")
    if mapping not in ("covariant piola", "contravariant piola"):
        raise ValueError(f"Unsupported mapping for trimmed serendipity 1-forms: {mapping}")
    if mapping == "contravariant piola" and dim != 2:
        raise ValueError("Trimmed serendipity face elements require a quadrilateral")

    cube = flatten_reference_cube(ref_el)
    expansion = HypercubeExpansionSet(cube)
    total_degree = degree + dim - 2
    P, B, H = serendipity_factors(expansion, total_degree)
    axes = np.eye(dim)[:, :, None]

    basis = trimmed_edges(degree, P, H)

    # Extend the two tangential components of each face.
    for i, j in reversed(list(combinations(range(dim), 2))):
        u, v = axes[i], axes[j]
        F = []
        for r in range(degree - 2):
            for b in range(r + 1):
                a = r - b
                F.append(u * P[i, b] * B[j, a])
                F.append(v * B[i, a] * P[j, b] if dim == 3 else v * B[i, b] * P[j, a])
        tilde = trimmed_face(degree, P, B, i, j)
        if dim == 2:
            basis.extend(F + tilde)
        else:
            for hat in H[3-i-j]:
                basis.extend(hat * phi for phi in tilde + F)

    if dim == 3:
        # Form the interior bubbles with two transverse bubble factors.
        def bubble(i: int, alpha: tuple[int, ...]) -> np.ndarray:
            """Return a bubble in direction i with Legendre degrees alpha."""
            return axes[i] * np.prod([(P if j == i else B)[j, a]
                                      for j, a in enumerate(alpha)], axis=0)

        m = degree - 4
        for r in range(m):
            for alpha in reversed(mis(dim, r)):
                basis.extend(bubble(i, alpha) for i in range(dim))

        # Start with the transverse powers and pair the two directions
        # in each coordinate plane. For a constant multiplier only two
        # of the three pairwise differences are independent.
        unit = np.eye(dim, dtype=int)
        for i in range(dim):
            for alpha in mis(dim, m):
                if alpha[i] == 0 and sum(a > 0 for a in alpha) <= 1:
                    basis.append(bubble(i, alpha))
        for a in range(m):
            for i, j in combinations(range(dim), 2):
                alpha = a*unit[i] + (m-1-a)*unit[j]
                if alpha.any() or i == 0:
                    basis.append(bubble(i, alpha + unit[i]) - bubble(j, alpha + unit[j]))

        # Complete the transverse polynomials and the two independent
        # differences for each mixed monomial of degree m-1.
        for i in range(dim):
            for alpha in mis(dim, m):
                if alpha[i] == 0 and sum(a > 0 for a in alpha) == 2:
                    basis.append(bubble(i, alpha))
        for alpha in mis(dim, m-1):
            support = np.flatnonzero(alpha)
            if len(support) < 2:
                continue
            i = support[0]
            for j in range(dim):
                if j != i and (j not in support or len(support) == dim):
                    basis.append(bubble(i, alpha + unit[i]) - bubble(j, alpha + unit[j]))

    coeffs = np.array(basis)
    if mapping == "contravariant piola":
        coeffs = np.stack((-coeffs[:, 1], coeffs[:, 0]), axis=1)
    return PolynomialSet(cube, degree, total_degree, expansion, coeffs)


class TrimmedSerendipityOneForm(CiarletElement):
    """Vector proxies for trimmed serendipity 1-forms on squares and cubes.

    See Gillette, Kloefkorn and Sanders, *Computational Serendipity and
    Tensor Product Finite Element Differential Forms*, Tables 3.1 and 3.2.
    """

    def __init__(self, ref_el: Cell, degree: int, mapping: str) -> None:
        poly_set = TrimmedSerendipityOneFormSpace(ref_el, degree, mapping)
        dual = SerendipityDualSet(ref_el, degree, mapping, trimmed=True)
        super().__init__(poly_set, dual, degree, formdegree=1, mapping=mapping,
                         ref_complex=ref_el, recombine_dual=True)


class TrimmedSerendipityCurl(TrimmedSerendipityOneForm):
    """H(curl) proxy for trimmed serendipity 1-forms (Gillette, Kloefkorn and Sanders, Tables 3.1 and 3.2)."""

    def __init__(self, ref_el: Cell, degree: int) -> None:
        super().__init__(ref_el, degree, mapping="covariant piola")
