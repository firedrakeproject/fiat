from FIAT import finite_element, dual_set, macro, polynomial_set
from FIAT.check_format_variant import parse_quadrature_scheme
from FIAT.functional import FrobeniusIntegralMoment, TensorBidirectionalIntegralMoment
from FIAT.quadrature import FacetQuadratureRule
from FIAT.quadrature_schemes import create_quadrature
from FIAT.reference_element import TETRAHEDRON, TRIANGLE, ufc_simplex
import numpy


def JohnsonMercierSpace(ref_el, degree):
    """Construct the Johnson-Mercier stress space on the Alfeld split."""
    if not (ref_el.shape == TRIANGLE and degree == 1 or ref_el.shape == TETRAHEDRON and degree >= 1):
        raise ValueError("Johnson-Mercier requires degree 1 on triangles or degree >= 1 on tetrahedra")

    ref_complex = macro.AlfeldSplit(ref_el)
    stresses = macro.HDivSymPolynomialSet(ref_complex, degree)
    if degree == 1:
        return stresses

    # Require the divergence to equal its L2 projection onto P_{k-1}(T)^d.
    sd = ref_el.get_spatial_dimension()
    Q = create_quadrature(ref_complex, 2*(degree-1))
    qpts, qwts = Q.get_points(), Q.get_weights()
    tab = stresses.tabulate(qpts, 1)
    divergence = sum(tab[alpha][:, alpha.index(1)] for alpha in tab if sum(alpha) == 1)

    P = polynomial_set.ONPolynomialSet(ref_el, degree-1, scale="orthonormal")
    phis = P.tabulate(qpts)[(0,) * sd]
    coefficients = numpy.dot(divergence, (phis * qwts).T)
    projection = numpy.dot(coefficients, phis)
    constraints = (divergence - projection).reshape(len(stresses), -1).T
    return stresses.recombine(polynomial_set.spanning_basis(constraints, nullspace=True))


class JohnsonMercierDualSet(dual_set.DualSet):
    def __init__(self, ref_complex, degree, variant=None, quad_scheme=None, bubbles=True):
        if variant is not None:
            raise ValueError(f"Johnson-Mercier does not have the {variant} variant")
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

        if degree > 1 and bubbles:
            # Use the same basis of the kernel of the facet and cell moments
            # on every tetrahedron.
            stresses = JohnsonMercierSpace(ufc_simplex(sd), degree)
            moments = JohnsonMercierDualSet(stresses.get_reference_element(), degree, bubbles=False)
            dualmat = moments.to_riesz(stresses)
            moment_matrix = numpy.tensordot(dualmat, stresses.get_coeffs(), axes=((1, 2, 3),)*2)
            kernel = polynomial_set.spanning_basis(moment_matrix, nullspace=True)
            bubble_space = stresses.recombine(kernel)

            # Map the reference bubble moments by the dual of the double Piola map.
            Q = parse_quadrature_scheme(ref_complex, 2*degree, quad_scheme)
            ref_qpts = ref_el.compute_barycentric_coordinates(Q.get_points())[:, 1:]
            ref_bubbles = bubble_space.tabulate(ref_qpts)[(0,) * sd]
            J = ref_el.compute_tangents(sd, 0).T
            weights = abs(numpy.linalg.det(J)) * macro.pullback(ref_bubbles, "double covariant piola", J=J)
            nodes.extend(FrobeniusIntegralMoment(ref_el, Q, weight) for weight in weights)

        entity_ids[sd][0].extend(range(cur, len(nodes)))
        super().__init__(nodes, ref_el, entity_ids)


class JohnsonMercier(finite_element.CiarletElement):
    """The Johnson-Mercier finite element.

    At degree one use the element of Gopalakrishnan, Guzmán and Lee
    (arXiv:2403.13189). For higher degrees restrict the stress space of
    Guzmán and Huang (arXiv:2607.01933, Section 4.2) to stresses whose
    divergence is a single polynomial on the tetrahedron.
    """

    def __init__(self, ref_el, degree=1, variant=None, quad_scheme=None):
        poly_set = JohnsonMercierSpace(ref_el, degree)
        ref_complex = poly_set.get_reference_element()
        dual = JohnsonMercierDualSet(ref_complex, degree, variant=variant, quad_scheme=quad_scheme)
        formdegree = ref_el.get_spatial_dimension() - 1
        mapping = "double contravariant piola"
        super().__init__(poly_set, dual, degree, formdegree, mapping=mapping)
