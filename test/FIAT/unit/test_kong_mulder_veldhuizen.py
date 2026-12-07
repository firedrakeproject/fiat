import itertools
import math
import numpy as np
import pytest

from FIAT.reference_element import UFCInterval, UFCTriangle, UFCTetrahedron, UFCQuadrilateral
from FIAT import create_quadrature, make_quadrature, polynomial_set
from FIAT.kong_mulder_veldhuizen import KongMulderVeldhuizen as KMV
from FIAT.kong_mulder_veldhuizen import barycentric_monomial_span, KongMulderVeldhuizenSpace
from FIAT.lagrange import Lagrange
from FIAT.macro import AlfeldSplit, IsoSplit, PowellSabinSplit
from FIAT.quadrature_schemes import simplex_barycentric_orbit

I = UFCInterval()
T = UFCTriangle()
Te = UFCTetrahedron()


@pytest.mark.parametrize("p_d", [(1, 1), (2, 3), (3, 4), (4, 6)])
def test_kmv_quad_tet_schemes(p_d):  # noqa: W503
    fct = math.factorial
    p, d = p_d
    q = create_quadrature(Te, p, "KMV")
    for i in range(d + 1):
        for j in range(d + 1 - i):
            for k in range(d + 1 - i - j):
                trueval = fct(i) * fct(j) * fct(k) / fct(i + j + k + 3)
                assert (
                    np.abs(
                        trueval -
                        q.integrate(lambda x: x[0] ** i * x[1] ** j * x[2] ** k)
                    ) <
                    1.0e-10
                )


@pytest.mark.parametrize("p_d", [(1, 1), (2, 3), (3, 5), (4, 7), (5, 9), (6, 11)])
def test_kmv_quad_tri_schemes(p_d):
    fct = math.factorial
    p, d = p_d
    q = create_quadrature(T, p, "KMV")
    for i in range(d + 1):
        for j in range(d + 1 - i):
            trueval = fct(i) * fct(j) / fct(i + j + 2)
            assert (
                np.abs(trueval - q.integrate(lambda x: x[0] ** i * x[1] ** j)) < 1.0e-10
            )


@pytest.mark.parametrize(
    "element_degree",
    [(KMV(T, 1), 1), (KMV(T, 2), 2), (KMV(T, 3), 3), (KMV(T, 4), 4), (KMV(T, 5), 5), (KMV(T, 6), 6)],
)
def test_Kronecker_property_tris(element_degree):
    """
    Evaluating the nodal basis at the special quadrature points should
    have a Kronecker property.  Also checks that the basis functions
    and quadrature points are given the same ordering.
    """
    element, degree = element_degree
    qr = create_quadrature(T, degree, scheme="KMV")
    (basis,) = element.tabulate(0, qr.get_points()).values()
    assert np.allclose(basis, np.eye(*basis.shape))


@pytest.mark.parametrize(
    "element_degree", [(KMV(Te, 1), 1), (KMV(Te, 2), 2), (KMV(Te, 3), 3), (KMV(Te, 4), 4)]
)
def test_Kronecker_property_tets(element_degree):
    """
    Evaluating the nodal basis at the special quadrature points should
    have a Kronecker property.  Also checks that the basis functions
    and quadrature points are given the same ordering.
    """
    element, degree = element_degree
    qr = create_quadrature(Te, degree, scheme="KMV")
    (basis,) = element.tabulate(0, qr.get_points()).values()
    assert np.allclose(basis, np.eye(*basis.shape))


@pytest.mark.parametrize("degree", [2, 3, 4])
def test_edge_degree(degree):
    """Verify that the outer edges of a degree KMV element
       are indeed of degree and the interior is of degree+1"""
    # create a degree+1 polynomial
    I = UFCInterval()
    # an exact quad. rule for a degree+1 polynomial on the UFCinterval
    qr = make_quadrature(I, degree + 1)
    W = np.diag(qr.wts)
    sd = I.get_spatial_dimension()
    pset = polynomial_set.ONPolynomialSet(I, degree + 1, (sd,))
    pset = pset.take([degree + 1])
    # tabulate at the quadrature points
    interval_vals = pset.tabulate(qr.get_points())[(0,)]
    interval_vals = np.squeeze(interval_vals)
    # create degree KMV element (should have degree outer edges and degree+1 edge in center)
    T = UFCTriangle()
    element = KMV(T, degree)
    # tabulate values on an edge of the KMV element
    for e in range(3):
        edge_values = element.tabulate(0, qr.get_points(), (1, e))[(0, 0)]
        # degree edge should be orthogonal to degree+1 ONpoly edge values
        result = edge_values @ W @ interval_vals.T
        assert np.allclose(np.sum(result), 0.0)


@pytest.mark.parametrize(
    "element_degree",
    [(KMV(T, 1), 1), (KMV(T, 2), 2), (KMV(T, 3), 3), (KMV(T, 4), 4), (KMV(T, 5), 5), (KMV(T, 6), 6)],
)
def test_interpolate_monomials_tris(element_degree):
    element, degree = element_degree

    # ordered the same way as KMV nodes
    pts = create_quadrature(T, degree, "KMV").pts

    Q = make_quadrature(T, 2 * degree)
    phis = element.tabulate(0, Q.pts)[0, 0]
    print("deg", degree)
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            m = lambda x: x[0] ** i * x[1] ** j
            dofs = np.array([m(pt) for pt in pts])
            interp = phis.T @ dofs
            matqp = np.array([m(pt) for pt in Q.pts])
            err = 0.0
            for k in range(phis.shape[1]):
                err += Q.wts[k] * (interp[k] - matqp[k]) ** 2
            assert np.sqrt(err) <= 1.0e-12


@pytest.mark.parametrize(
    "element_degree", [(KMV(Te, 1), 1), (KMV(Te, 2), 2), (KMV(Te, 3), 3), (KMV(Te, 4), 4)]
)
def test_interpolate_monomials_tets(element_degree):
    element, degree = element_degree

    # ordered the same way as KMV nodes
    pts = create_quadrature(Te, degree, "KMV").pts

    Q = make_quadrature(Te, 2 * degree)
    phis = element.tabulate(0, Q.pts)[0, 0, 0]
    print("deg", degree)
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            for k in range(degree + 1 - i - j):
                m = lambda x: x[0] ** i * x[1] ** j * x[2] ** k
                dofs = np.array([m(pt) for pt in pts])
                interp = phis.T @ dofs
                matqp = np.array([m(pt) for pt in Q.pts])
                err = 0.0
                for kk in range(phis.shape[1]):
                    err += Q.wts[kk] * (interp[kk] - matqp[kk]) ** 2
                assert np.sqrt(err) <= 1.0e-12


@pytest.mark.parametrize("barycentric,expected_size", [
    ((0.25, 0.25, 0.25, 0.25), 1),
    ((1, 0, 0, 0), 4),
    ((0.5, 0.5, 0, 0), 6),
    ((2, 1, 1, 0), 12),
    ((3, 2, 1, 0), 24),
    ((2, 1, 1), 3),
])
def test_simplex_barycentric_orbit(barycentric: tuple, expected_size: int) -> None:
    orbit = simplex_barycentric_orbit(barycentric)
    assert len(orbit) == expected_size
    assert orbit == sorted(set(itertools.permutations(barycentric)))
    assert tuple(barycentric) in orbit


def complete_degree(cell, degree: int) -> list[tuple]:
    """Orbit representatives of all barycentric monomials of a given degree."""
    sd = cell.get_spatial_dimension()
    return sorted({tuple(sorted(alpha)) for alpha in polynomial_set.mis(sd + 1, degree)})


def span_dimension(cell, *poly_sets) -> int:
    """Dimension of the joint span of polynomial sets, from their values."""
    sd = cell.get_spatial_dimension()
    degree = max(P.get_embedded_degree() for P in poly_sets)
    Q = create_quadrature(cell, 2 * degree)
    values = np.vstack([P.tabulate(Q.get_points())[(0,) * sd] for P in poly_sets])
    return np.linalg.matrix_rank(values * np.sqrt(Q.get_weights()), tol=1e-10)


@pytest.mark.parametrize("cell", [I, T, Te])
@pytest.mark.parametrize("degree", range(6))
def test_barycentric_monomial_span_complete_degree(cell, degree: int) -> None:
    """The orbits of all degree-k barycentric monomials span P_k."""
    span = barycentric_monomial_span(cell, complete_degree(cell, degree))
    Pk = polynomial_set.ONPolynomialSet(cell, degree)
    assert len(span) == len(Pk) == span_dimension(cell, span, Pk)


@pytest.mark.parametrize("cell", [I, T, Te])
def test_barycentric_monomial_span_contains_orbits(cell) -> None:
    """Every monomial in the orbits, including bubble products, lies in the span."""
    sd = cell.get_spatial_dimension()
    representatives = [(1,) * (sd + 1), (2,) * (sd + 1), (2, 1) + (0,) * (sd - 1)]
    span = barycentric_monomial_span(cell, representatives)
    alphas = [alpha for rep in representatives for alpha in simplex_barycentric_orbit(rep)]
    assert span.get_embedded_degree() == 2 * (sd + 1)
    assert len(span) <= len(alphas)

    Q = create_quadrature(cell, 2 * span.get_embedded_degree())
    pts = Q.get_points()
    basis = span.tabulate(pts)[(0,) * sd]
    bary = cell.compute_barycentric_coordinates(pts)
    monomials = np.array([np.prod(bary ** np.array(alpha), axis=1) for alpha in alphas])
    coefficients, *_ = np.linalg.lstsq(basis.T, monomials.T)
    assert np.allclose(np.dot(coefficients.T, basis), monomials)


def test_barycentric_monomial_span_ml4n65() -> None:
    """P4 plus the enrichment of the 65-node degree-4 mass-lumped tetrahedron.

    Geevers, Mulder and van der Vegt, New higher-order mass-lumped
    tetrahedral elements for wave propagation modelling, Table 3.
    """
    enrichment = [(2, 1, 1, 0), (2, 2, 1, 0), (2, 2, 2, 0),
                  (2, 1, 1, 1), (2, 2, 1, 1), (2, 2, 2, 1), (2, 2, 2, 2)]
    space = barycentric_monomial_span(Te, complete_degree(Te, 4) + enrichment)
    P4 = polynomial_set.ONPolynomialSet(Te, 4)
    assert space.get_embedded_degree() == 8
    assert len(space) == 65 == span_dimension(Te, space, P4)


@pytest.mark.parametrize("cell,exponents", [
    (T, []),
    (T, [(1, 1)]),
    (T, [(1, -1, 2)]),
    (UFCQuadrilateral(), [(1, 1)]),
])
def test_barycentric_monomial_span_invalid(cell, exponents: list) -> None:
    with pytest.raises(ValueError):
        barycentric_monomial_span(cell, exponents)


@pytest.mark.parametrize("cell", [T, Te])
@pytest.mark.parametrize("split", [AlfeldSplit, PowellSabinSplit, IsoSplit])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_barycentric_monomial_span_split(cell, split, degree: int) -> None:
    """On a split simplex, the degree-k orbits span the continuous piecewise P_k."""
    ref_el = split(cell)
    span = barycentric_monomial_span(ref_el, complete_degree(ref_el, degree))
    lagrange = Lagrange(ref_el, degree).get_nodal_basis()
    assert len(span) == len(lagrange) == span_dimension(ref_el, span, lagrange)


def test_kmv_space_ml4n65() -> None:
    """The degree-4 KMV space on a tetrahedron is the 65-dimensional ML4n65 space."""
    space = KongMulderVeldhuizenSpace(Te, 4)
    P4 = polynomial_set.ONPolynomialSet(Te, 4)
    assert space.get_embedded_degree() == 8
    assert len(space) == 65 == span_dimension(Te, space, P4)


@pytest.mark.parametrize("cell,degree", [(T, 7), (Te, 5)])
def test_kmv_space_unsupported_degree(cell, degree: int) -> None:
    with pytest.raises(ValueError):
        KongMulderVeldhuizenSpace(cell, degree)


KMV_CASES = [(I, p) for p in range(1, 7)] + [(T, p) for p in range(1, 7)] + [(Te, p) for p in range(1, 5)]

# Number of nodes on each vertex, edge, face and cell interior
KMV_ENTITY_DOFS = {
    (T, 1): (1, 0, 0),
    (T, 2): (1, 1, 1),
    (T, 3): (1, 2, 3),
    (T, 4): (1, 3, 6),
    (T, 5): (1, 4, 15),
    (T, 6): (1, 5, 21),
    (Te, 1): (1, 0, 0, 0),
    (Te, 2): (1, 1, 1, 1),
    (Te, 3): (1, 2, 3, 4),
    (Te, 4): (1, 3, 7, 15),
}


@pytest.mark.parametrize("cell,degree", KMV_CASES)
def test_kmv_quadrature_positive_weights(cell, degree: int) -> None:
    Q = create_quadrature(cell, degree, "KMV")
    assert np.all(Q.get_weights() > 0)


@pytest.mark.parametrize("variant", [None, "alfeld"])
@pytest.mark.parametrize("cell,degree", [(cell, p) for cell, p in KMV_CASES if p > 1])
def test_kmv_quadrature_accuracy(cell, degree: int, variant) -> None:
    """The KMV rule integrates the KMV space times P_{p-2} exactly.

    This is the accuracy condition of Geevers, Mulder and van der Vegt,
    eq. (14), which retains the order of convergence after mass lumping.
    """
    element = KMV(cell, degree, variant=variant)
    ref_el = element.get_reference_complex()
    sd = ref_el.get_spatial_dimension()
    test_space = polynomial_set.ONPolynomialSet(cell, degree - 2)

    def moments(Q):
        pts = Q.get_points()
        basis = element.tabulate(0, pts)[(0,) * sd]
        test_functions = test_space.tabulate(pts)[(0,) * sd]
        return np.dot(basis * Q.get_weights(), test_functions.T)

    Q_kmv = create_quadrature(ref_el, degree, "KMV")
    Q_exact = create_quadrature(ref_el, element.degree() + degree - 2)
    assert np.allclose(moments(Q_kmv), moments(Q_exact), rtol=0, atol=1e-12)


@pytest.mark.parametrize("variant", [None, "alfeld", "iso"])
@pytest.mark.parametrize("cell,degree", KMV_CASES)
def test_kmv_unisolvence(cell, degree: int, variant) -> None:
    """The KMV space contains P_p and is unisolvent for evaluation at the KMV points."""
    element = KMV(cell, degree, variant=variant)
    ref_el = element.get_reference_complex()
    space = KongMulderVeldhuizenSpace(ref_el, degree)
    dual = element.get_dual_set()

    Pk = polynomial_set.ONPolynomialSet(cell, degree)
    assert len(space) == len(dual) == span_dimension(ref_el, space, Pk)

    vandermonde = np.dot(dual.to_riesz(space), space.get_coeffs().T)
    assert np.linalg.matrix_rank(vandermonde) == len(dual)


@pytest.mark.parametrize("cell,degree", KMV_ENTITY_DOFS)
def test_kmv_entity_dofs(cell, degree: int) -> None:
    element = KMV(cell, degree)
    entity_dofs = element.entity_dofs()
    expected = KMV_ENTITY_DOFS[cell, degree]
    for dim, num_dofs in enumerate(expected):
        assert all(len(dofs) == num_dofs for dofs in entity_dofs[dim].values())
    top = cell.get_topology()
    assert element.space_dimension() == sum(n * len(top[dim]) for dim, n in enumerate(expected))


@pytest.mark.parametrize("cell,degree", [(T, 7), (Te, 5)])
def test_kmv_unsupported_degree(cell, degree: int) -> None:
    with pytest.raises(NotImplementedError):
        KMV(cell, degree)
