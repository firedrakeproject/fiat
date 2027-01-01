from math import comb

import pytest
import numpy

from FIAT import JohnsonMercier, Nedelec
from FIAT.polynomial_set import ONPolynomialSet, ONSymTensorPolynomialSet
from FIAT.reference_element import ufc_simplex
from FIAT.quadrature_schemes import create_quadrature

from ..utils import span_equal, span_greater_equal


def make_cell(name):
    cell, deform = name.split("-")
    dim = {"T": 2, "S": 3}[cell]
    K = ufc_simplex(dim)
    if deform == "phys":
        if dim == 2:
            K.vertices = ((0.0, 0.0), (2.0, 0.1), (0.0, 1.0))
        else:
            K.vertices = ((0, 0, 0), (1., 0.1, -0.37),
                          (0.01, 0.987, -.23), (-0.1, -0.2, 1.38))
    return K


@pytest.mark.parametrize("name", ("T-ref", "T-phys", "S-ref", "S-phys"))
def test_johnson_mercier_divergence_rigid_body_motions(name):
    # test that the divergence of interior JM basis functions is orthogonal to
    # the rigid-body motions
    cell = make_cell(name)
    degree = 1
    variant = None
    sd = cell.get_spatial_dimension()
    JM = JohnsonMercier(cell, degree, variant=variant)

    ref_complex = JM.get_reference_complex()
    Q = create_quadrature(ref_complex, 2*(degree)-1)
    qpts, qwts = Q.get_points(), Q.get_weights()

    tab = JM.tabulate(1, qpts)
    div = sum(tab[alpha][:, alpha.index(1), :, :] for alpha in tab if sum(alpha) == 1)

    # construct rigid body motions
    N1 = Nedelec(cell, 1)
    N1_at_qpts = N1.tabulate(0, qpts)
    rbms = N1_at_qpts[(0,)*sd]
    ells = rbms * qwts[None, None, :]

    edofs = JM.entity_dofs()
    idofs = edofs[sd][0]
    L = numpy.tensordot(div, ells, axes=((1, 2), (1, 2)))
    assert numpy.allclose(L[idofs], 0)

    if variant == "divergence":
        edofs = JM.entity_dofs()
        cdofs = []
        for entity in edofs[sd-1]:
            cdofs.extend(edofs[sd-1][entity][:sd])
        D = L[cdofs]
        M = numpy.tensordot(rbms, ells, axes=((1, 2), (1, 2)))
        X = numpy.linalg.solve(M, D.T)
        assert numpy.allclose(numpy.tensordot(X, rbms, axes=(0, 0)), div[cdofs])


@pytest.fixture(scope="module", params=("T-ref", "T-phys", "S-ref", "S-phys"))
def cell(request):
    return make_cell(request.param)


@pytest.fixture(scope="module", params=(2, 3))
def element(cell, request):
    return JohnsonMercier(cell, request.param)


@pytest.mark.parametrize("sd", [2, 3])
def test_invalid_degree(sd):
    with pytest.raises(ValueError, match="degree >= 1"):
        JohnsonMercier(ufc_simplex(sd), 0)


def test_dimension(element, cell):
    d = cell.get_spatial_dimension()
    k = element.degree()
    # Subtract the interior traction jumps and the broken divergence modes.
    stresses = (d+1) * comb(d+1, 2) * comb(k+d, d)
    jumps = comb(d+1, 2) * d * comb(k+d-1, d-1)
    assert element.space_dimension() == stresses - jumps - d**2 * comb(k+d-1, d)


def test_full_polynomials(element, cell):
    d = cell.get_spatial_dimension()
    k = element.degree()
    pts = create_quadrature(element.get_reference_complex(), 2*k).get_points()
    stresses = element.tabulate(0, pts)[(0,)*d]
    polynomials = ONSymTensorPolynomialSet(cell, k)
    assert span_greater_equal(stresses, polynomials.tabulate(pts)[(0,)*d])


def test_traction(element, cell):
    d = cell.get_spatial_dimension()
    k = element.degree()
    face = cell.construct_subelement(d-1)
    pts = create_quadrature(face, 2*k).get_points()
    polynomials = ONPolynomialSet(face, k, shape=(d,))
    face_values = polynomials.tabulate(pts)[(0,)*(d-1)]
    for facet, dofs in element.entity_dofs()[d-1].items():
        stresses = element.tabulate(0, pts, entity=(d-1, facet))[(0,)*d]
        traction = numpy.einsum("bijq,j->biq", stresses, cell.compute_scaled_normal(facet))
        assert len(dofs) == len(polynomials)
        assert span_equal(traction[dofs], face_values)
        assert numpy.allclose(numpy.delete(traction, dofs, axis=0), 0, atol=1.e-10)


def test_divergence_image(element, cell):
    d = cell.get_spatial_dimension()
    k = element.degree()
    pts = create_quadrature(element.get_reference_complex(), 2*(k-1)).get_points()
    tab = element.tabulate(1, pts)
    divergence = sum(tab[alpha][:, alpha.index(1)] for alpha in tab if sum(alpha) == 1)
    polynomials = ONPolynomialSet(cell, k-1, shape=(d,))
    assert span_equal(divergence, polynomials.tabulate(pts)[(0,)*d])


def test_commuting_divergence(element, cell):
    d = cell.get_spatial_dimension()
    k = element.degree()
    Q = create_quadrature(element.get_reference_complex(), 2*k)
    pts, wts = Q.get_points(), Q.get_weights()
    # Interpolate a stress of degree k+1 with divergence (k+d) x x_0^{k-1}.
    stress = lambda x: numpy.outer(x, x) * x[0]**(k-1)
    divergence = (k+d) * pts.T * pts[:, 0]**(k-1)
    coeffs = [node(stress) for node in element.dual_basis()]
    tab = element.tabulate(1, pts)
    div_basis = sum(tab[alpha][:, alpha.index(1)] for alpha in tab if sum(alpha) == 1)
    error = divergence - numpy.tensordot(coeffs, div_basis, axes=(0, 0))
    polynomials = ONPolynomialSet(cell, k-1)
    phis = polynomials.tabulate(pts)[(0,)*d]
    assert numpy.allclose((error * wts) @ phis.T, 0, atol=1.e-10)
