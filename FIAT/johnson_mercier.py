from functools import cache

from FIAT import finite_element, dual_set, macro, polynomial_set
from FIAT.check_format_variant import parse_quadrature_scheme
from FIAT.functional import FrobeniusIntegralMoment, TensorBidirectionalIntegralMoment
from FIAT.quadrature import FacetQuadratureRule
from FIAT.reference_element import TETRAHEDRON, TRIANGLE, ufc_simplex
import numpy


def _stress_space(ref_complex: macro.AlfeldSplit, degree: int) -> polynomial_set.PolynomialSet:
    """Restrict the divergence of the higher-order stresses to the parent cell.

    Parameters
    ----------
    ref_complex : FIAT.macro.AlfeldSplit
        The split simplex.
    degree : int
        The polynomial degree of the stresses.

    Returns
    -------
    FIAT.polynomial_set.PolynomialSet
        The Johnson-Mercier stress space.
    """
    stresses = macro.HDivSymPolynomialSet(ref_complex, degree)
    if degree == 1:
        return stresses

    # Test div against the orthogonal complement of P_{k-1}(T) in DG_{k-1}.
    Q = parse_quadrature_scheme(ref_complex, 2*(degree-1))
    pts, wts = Q.get_points(), Q.get_weights()
    coarse = polynomial_set.ONPolynomialSet(ref_complex.get_parent(), degree-1).tabulate_new(pts)
    broken = polynomial_set.ONPolynomialSet(ref_complex, degree-1).tabulate_new(pts)
    gram = (coarse * wts) @ broken.T
    complement = polynomial_set.spanning_basis(gram, nullspace=True) @ broken
    tab = stresses.tabulate(pts, 1)
    div = sum(tab[a][:, a.index(1)] for a in tab if sum(a) == 1)
    moments = div @ (complement * wts).T
    kernel = polynomial_set.spanning_basis(moments.reshape(len(stresses), -1).T, nullspace=True)
    return stresses.recombine(kernel)


class JohnsonMercierDualSet(dual_set.DualSet):
    def __init__(self, ref_complex, degree, variant=None, quad_scheme=None):
        ref_el = ref_complex.get_parent()
        shape = ref_el.get_shape()
        if not (shape == TRIANGLE and degree == 1 or shape == TETRAHEDRON and degree >= 1):
            raise ValueError("Johnson-Mercier requires degree 1 on triangles or degree >= 1 on tetrahedra")
        if variant is not None:
            raise ValueError(f"Johnson-Mercier does not have the {variant} variant")
        nodes, entity_ids = self._moments(ref_complex, degree, quad_scheme)
        if degree > 1:
            # Map the reference kernel moments by the dual of the double Piola map.
            bubbles = _reference_bubbles(degree)
            Q = parse_quadrature_scheme(ref_complex, 2*degree, quad_scheme)
            pts = ref_el.compute_barycentric_coordinates(Q.get_points())[:, 1:]
            J = ref_el.compute_tangents(3, 0).T
            phis = macro.pullback(bubbles.tabulate_new(pts), "double covariant piola", J=J)
            phis *= abs(numpy.linalg.det(J))
            cur = len(nodes)
            nodes.extend(FrobeniusIntegralMoment(ref_el, Q, phi) for phi in phis)
            entity_ids[3][0].extend(range(cur, len(nodes)))

        super().__init__(nodes, ref_el, entity_ids)

    @staticmethod
    def _moments(ref_complex: macro.AlfeldSplit, degree: int, quad_scheme: str | None) -> tuple[list, dict]:
        """Construct the traction and parent-cell moments.

        Parameters
        ----------
        ref_complex : FIAT.macro.AlfeldSplit
            The split simplex.
        degree : int
            The polynomial degree of the stresses.
        quad_scheme : str or None
            The quadrature scheme for the moments.

        Returns
        -------
        tuple
            The nodes and their entity indices.
        """
        ref_el = ref_complex.get_parent()
        top = ref_el.get_topology()
        sd = ref_el.get_spatial_dimension()
        entity_ids = {dim: {entity: [] for entity in sorted(top[dim])} for dim in sorted(top)}
        nodes = []

        # Face dofs: bidirectional (nn and nt) moments
        dim = sd - 1
        R = numpy.array([[0, 1], [-1, 0]])
        ref_facet = ref_el.construct_subelement(dim)
        Qref = parse_quadrature_scheme(ref_facet, 2*degree, quad_scheme)
        P = polynomial_set.ONPolynomialSet(ref_facet, degree, scale=1)
        phis = P.tabulate(Qref.get_points())[(0,) * dim]
        for f in sorted(top[dim]):
            cur = len(nodes)
            Q = FacetQuadratureRule(ref_el, dim, f, Qref, avg=True)
            thats = ref_el.compute_tangents(dim, f)
            if sd == 2:
                # Face moments of sigma.n against n P1 and t P1
                nhat = numpy.dot(R, *thats)
                components = (nhat, *thats)
            else:
                # Face moments of sigma.n against n Pk and (n x t_j) Pk
                nhat = numpy.cross(*thats)
                ncrosst = numpy.cross(nhat[None, :], thats, axis=1)
                components = (nhat, *ncrosst)

            nodes.extend(TensorBidirectionalIntegralMoment(ref_el, nhat, comp, Q, phi)
                         for phi in phis for comp in components)
            entity_ids[dim][f].extend(range(cur, len(nodes)))

        cur = len(nodes)
        # Interior dofs: moments for each independent component
        n = list(map(ref_el.compute_scaled_normal, sorted(top[sd-1])))
        # Include symmetric gradients of P_{k-1} for commuting divergence.
        moment_degree = max(0, degree-2)
        Q = parse_quadrature_scheme(ref_complex, 2*degree-1, quad_scheme)
        P = polynomial_set.ONPolynomialSet(ref_el, moment_degree, scale="L2 piola")
        phis = P.tabulate(Q.get_points())[(0,) * sd]
        nodes.extend(TensorBidirectionalIntegralMoment(ref_el, n[i+1], n[j+1], Q, phi)
                     for phi in phis for i in range(sd) for j in range(i, sd))

        entity_ids[sd][0].extend(range(cur, len(nodes)))

        return nodes, entity_ids


@cache
def _reference_bubbles(degree: int) -> polynomial_set.PolynomialSet:
    """Compute the kernel of the traction and parent-cell moments once per degree.

    Parameters
    ----------
    degree : int
        The polynomial degree of the stresses.

    Returns
    -------
    FIAT.polynomial_set.PolynomialSet
        Divergence-free stresses with zero traction and zero parent-cell moments.
    """
    ref_el = ufc_simplex(3)
    ref_complex = macro.AlfeldSplit(ref_el)
    stresses = _stress_space(ref_complex, degree)
    nodes, entity_ids = JohnsonMercierDualSet._moments(ref_complex, degree, None)
    dual = dual_set.DualSet(nodes, ref_el, entity_ids)
    weights = dual.to_riesz(stresses).reshape(len(dual), -1)
    moments = weights @ stresses.get_coeffs().reshape(len(stresses), -1).T
    return stresses.recombine(polynomial_set.spanning_basis(moments, nullspace=True))


class JohnsonMercier(finite_element.CiarletElement):
    """The Johnson-Mercier finite element.

    At degree one use the element of Gopalakrishnan, Guzmán and Lee
    (arXiv:2403.13189). For higher degrees restrict the stress space of
    Guzmán and Huang (arXiv:2607.01933, Section 4.2) to stresses whose
    divergence is a single polynomial on the tetrahedron.
    """

    def __init__(self, ref_el, degree=1, variant=None, quad_scheme=None):
        ref_complex = macro.AlfeldSplit(ref_el)
        dual = JohnsonMercierDualSet(ref_complex, degree, variant=variant, quad_scheme=quad_scheme)
        poly_set = _stress_space(ref_complex, degree)
        formdegree = ref_el.get_spatial_dimension() - 1
        mapping = "double contravariant piola"
        super().__init__(poly_set, dual, degree, formdegree, mapping=mapping)
