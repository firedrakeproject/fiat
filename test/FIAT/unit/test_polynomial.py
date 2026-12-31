# Copyright (C) 2024 Pablo Brubeck
#
# This file is part of FIAT.
#
# FIAT is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# FIAT is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with FIAT. If not, see <http://www.gnu.org/licenses/>.

from itertools import chain
from unittest.mock import patch

import numpy
import pytest
import sympy

from FIAT import expansions, polynomial_set, reference_element
from FIAT.bernstein import BernsteinPolynomialSet
from FIAT.lagrange import Lagrange
from FIAT.macro import AlfeldSplit
from FIAT.quadrature_schemes import create_quadrature
from FIAT.raviart_thomas import RTSpace


@pytest.fixture(params=(1, 2, 3))
def cell(request):
    dim = request.param
    return reference_element.default_simplex(dim)


@pytest.mark.parametrize("dim", range(4))
def test_negative_polynomial_dimension(dim):
    cell = reference_element.default_simplex(dim)
    assert expansions.polynomial_dimension(cell, -1) == 0


@pytest.mark.parametrize("variant", [None, "bubble", "dual"])
@pytest.mark.parametrize("split", [False, True])
def test_sum_preserves_lower_degree_modes(variant, split):
    cell = reference_element.ufc_simplex(2)
    if split:
        cell = AlfeldSplit(cell)
    P = polynomial_set.ONPolynomialSet(cell, 3, variant=variant)
    Q = polynomial_set.ONPolynomialSet(cell, 5, variant=variant).take([-1])
    pts = create_quadrature(cell, 10).get_points()
    basis = (P + Q).tabulate(pts)[0, 0]
    expected = P.tabulate(pts)[0, 0]
    coeffs, *_ = numpy.linalg.lstsq(basis.T, expected.T, rcond=None)
    numpy.testing.assert_allclose(coeffs.T @ basis, expected, atol=1e-12)


@pytest.mark.parametrize("variant", ["bubble", "dual"])
@pytest.mark.parametrize("degree", [1, 4])
@pytest.mark.parametrize("split", [False, True])
def test_gradient_of_jacobi_variants(variant, degree, split):
    cell = reference_element.ufc_simplex(2)
    if split:
        cell = AlfeldSplit(cell)
    P = polynomial_set.ONPolynomialSet(cell, degree, variant=variant)
    pts = create_quadrature(cell, 2*degree).get_points()
    values = P.tabulate(pts, 1)
    expected = numpy.stack((values[1, 0], values[0, 1]), axis=1)
    numpy.testing.assert_allclose(polynomial_set.grad(P).tabulate(pts)[0, 0], expected, atol=1e-12)


def alfeld_simplex(dim: int) -> AlfeldSplit:
    return AlfeldSplit(reference_element.ufc_simplex(dim))


@pytest.mark.parametrize("degree", [0, 1, 3])
@pytest.mark.parametrize("space", [(BernsteinPolynomialSet, reference_element.ufc_simplex),
                                   (polynomial_set.ONPolynomialSet, reference_element.ufc_simplex),
                                   (BernsteinPolynomialSet, alfeld_simplex),
                                   (polynomial_set.ONPolynomialSet, alfeld_simplex),
                                   (polynomial_set.HypercubePolynomialSet, reference_element.ufc_hypercube)])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_gradient_tabulation(space, dim, degree):
    family, make_cell = space
    cell = make_cell(dim)
    P = family(cell, degree)
    points = create_quadrature(cell, 2*degree + 1).get_points()
    tab = P.tabulate(points, 1)
    expected = numpy.stack([tab[a] for a in polynomial_set.mis(dim, 1)], axis=1)
    actual = polynomial_set.grad(P).tabulate(points)[(0,) * dim]
    numpy.testing.assert_allclose(actual, expected, atol=1e-13)


@pytest.mark.parametrize("degree", [1, 3])
@pytest.mark.parametrize("cell", [reference_element.ufc_simplex(1), alfeld_simplex(1)])
def test_lagrange_gradient(cell, degree):
    P = Lagrange(cell, degree).get_nodal_basis()
    points = create_quadrature(cell, 2*degree).get_points()
    expected = P.tabulate(points, 1)[1,]
    actual = polynomial_set.grad(P).tabulate(points)[0,][:, 0]
    numpy.testing.assert_allclose(actual, expected, atol=1e-13)


@pytest.mark.parametrize("variant", [None, "bubble", "dual"])
def test_gradient_embedded_degree(cell, variant):
    P = polynomial_set.ONPolynomialSet(cell, 3, variant=variant)
    assert polynomial_set.grad(P).get_embedded_degree() == 2


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("degree", [0, 2])
@pytest.mark.parametrize("space", [(polynomial_set.ONPolynomialSet, reference_element.ufc_simplex),
                                   (polynomial_set.HypercubePolynomialSet, reference_element.ufc_hypercube)])
def test_koszul_top_forms(dim, degree, space):
    family, make_cell = space
    cell = make_cell(dim)
    P = family(cell, degree)
    points = create_quadrature(cell, 8).get_points()
    x = points.T
    if dim == 2:
        x = numpy.array([-x[1], x[0]])
    expected = x * P.tabulate(points)[(0,) * dim][:, None, :]
    actual = polynomial_set.koszul(P).tabulate(points)[(0,) * dim]
    numpy.testing.assert_allclose(actual, expected, atol=1e-13)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("origin", [None, numpy.array([0.25, 0.25, 0.25])])
def test_koszul_two_forms(split, origin):
    cell = reference_element.ufc_simplex(3)
    if split:
        cell = AlfeldSplit(cell)
    family = BernsteinPolynomialSet if split else polynomial_set.ONPolynomialSet
    P = family(cell, 2, shape=(3,))
    points = create_quadrature(cell, 8).get_points()
    values = P.tabulate(points)[0, 0, 0]
    x = points if origin is None else points - origin
    expected = numpy.cross(values, x, axisa=1, axisc=1)
    actual = polynomial_set.koszul(P, origin=origin).tabulate(points)[0, 0, 0]
    numpy.testing.assert_allclose(actual, expected, atol=1e-13)


def test_perp_tabulation():
    cell = reference_element.ufc_simplex(2)
    V = polynomial_set.ONPolynomialSet(cell, 2, (2,))
    points = create_quadrature(cell, 4).get_points()
    u, v = V.tabulate(points)[0, 0].transpose(1, 0, 2)
    actual = polynomial_set.perp(V).tabulate(points)[0, 0]
    numpy.testing.assert_allclose(actual, numpy.stack((-v, u), axis=1))


@pytest.mark.parametrize("shape", [(), (2,), (2, 2)])
def test_polynomial_set_recombine(shape: tuple) -> None:
    cell = reference_element.default_simplex(2)
    poly_set = polynomial_set.ONPolynomialSet(cell, 1, shape=shape)
    coefficients = numpy.arange(2 * len(poly_set), dtype=float).reshape(2, len(poly_set))

    recombined = poly_set.recombine(coefficients)
    expected = numpy.tensordot(coefficients, poly_set.get_coeffs(), axes=(1, 0))

    assert recombined.get_shape() == shape
    assert numpy.array_equal(recombined.get_coeffs(), expected)


def test_polynomial_set_recombine_requires_one_column_per_polynomial() -> None:
    cell = reference_element.default_simplex(2)
    poly_set = polynomial_set.ONPolynomialSet(cell, 1)

    with pytest.raises(ValueError, match="one column per polynomial"):
        poly_set.recombine(numpy.eye(len(poly_set) + 1))


@pytest.mark.parametrize("dim,entity_dim,weights", [
    (2, 2, (1, 1/2)), (3, 3, (1, 2/3, 1/3)), (3, 2, (1, 1/2))])
def test_taylor_constrained_polynomial_set(dim, entity_dim, weights):
    cell = reference_element.ufc_simplex(dim)
    degree = len(weights) + 1
    poly_set = polynomial_set.ONPolynomialSet(cell, degree)
    constraints = {}
    vertices = cell.get_vertices()
    for entity, indices in cell.get_topology()[entity_dim].items():
        point, = cell.make_points(entity_dim, entity, entity_dim+1)
        constraints[point] = ([vertices[v] for v in indices], weights)
    with patch.object(poly_set, "tabulate", wraps=poly_set.tabulate) as tabulate:
        constrained = polynomial_set.TaylorConstrainedPolynomialSet(poly_set, constraints)
    tabulate.assert_called_once()
    assert len(constrained) == len(poly_set) - len(constraints)

    # The constraint is exact on polynomials of one degree less
    pts = cell.make_points(dim, 0, degree + dim + 1)
    V = constrained.tabulate(pts)[(0,) * dim]
    P = polynomial_set.ONPolynomialSet(cell, degree - 1).tabulate(pts)[(0,) * dim]
    coeffs, *_ = numpy.linalg.lstsq(V.T, P.T, rcond=None)
    assert numpy.allclose(V.T @ coeffs, P.T)


def test_hypercube_expansion_reconstruction():
    interval = reference_element.default_simplex(1)
    square = reference_element.TensorProductCell(interval, interval)
    expansion = expansions.HypercubeExpansionSet(reference_element.UFCQuadrilateral())
    points = create_quadrature(square, 6).get_points()
    actual = expansion.reconstruct(ref_el=square).tabulate(3, points)
    expected = expansion.tabulate(3, (points + 1) / 2)
    numpy.testing.assert_allclose(actual, expected, atol=1e-14)


@pytest.mark.parametrize("degree", [0, 1])
@pytest.mark.parametrize("scale", [None, 2.0])
def test_constant_mode_scale(cell, degree, scale):
    expansion = expansions.ExpansionSet(cell, scale=scale)
    expected = 1 / numpy.sqrt(cell.volume()) if scale is None else scale
    values = expansion.tabulate(degree, cell.get_vertices())
    numpy.testing.assert_allclose(values[0], expected)


@pytest.mark.parametrize("degree", [10])
def test_expansion_values(cell, degree):
    dim = cell.get_spatial_dimension()
    U = expansions.ExpansionSet(cell)
    dpoints = []
    rpoints = []

    numpyoints = 4
    interior = 1
    for alpha in reference_element.lattice_iter(interior, numpyoints+1-interior, dim):
        dpoints.append(tuple(2*numpy.array(alpha, dtype="d")/numpyoints-1))
        rpoints.append(tuple(2*sympy.Rational(a, numpyoints)-1 for a in alpha))

    Uvals = U.tabulate(degree, dpoints)
    idx = (lambda p: p, expansions.morton_index2, expansions.morton_index3)[dim-1]
    eta = sympy.DeferredVector("eta")
    half = sympy.Rational(1, 2)

    def duffy_coords(pt):
        if len(pt) == 1:
            return pt
        elif len(pt) == 2:
            eta0 = 2 * (1 + pt[0]) / (1 - pt[1]) - 1
            eta1 = pt[1]
            return eta0, eta1
        else:
            eta0 = 2 * (1 + pt[0]) / (-pt[1] - pt[2]) - 1
            eta1 = 2 * (1 + pt[1]) / (1 - pt[2]) - 1
            eta2 = pt[2]
            return eta0, eta1, eta2

    def basis(dim, p, q=0, r=0):
        if dim >= 1:
            f = sympy.jacobi(p, 0, 0, eta[0])
            f *= sympy.sqrt(half + p)
        if dim >= 2:
            f *= sympy.jacobi(q, 2*p+1, 0, eta[1]) * ((1 - eta[1])/2) ** p
            f *= sympy.sqrt(1 + p + q)
        if dim >= 3:
            f *= sympy.jacobi(r, 2*p+2*q+2, 0, eta[2]) * ((1 - eta[2])/2) ** (p+q)
            f *= sympy.sqrt(1 + half + p + q + r)
        return f

    def eval_basis(f, pt):
        return float(f.subs(dict(zip(eta, duffy_coords(pt)))))

    for i in range(degree + 1):
        for indices in polynomial_set.mis(dim, i):
            phi = basis(dim, *indices)
            exact = numpy.array([eval_basis(phi, r) for r in rpoints])
            uh = Uvals[idx(*indices)]
            assert numpy.allclose(uh, exact, atol=1E-14)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("variant", [None, "bubble"])
def test_high_order_expansion_derivatives(dim, variant):
    cell = reference_element.default_simplex(dim)
    degree = 5
    order = 4
    points = reference_element.make_lattice(cell.get_vertices(), 5, interior=1)

    fallback = expansions.ExpansionSet(cell, variant=variant)
    fallback.recurrence_order = 2
    expected = fallback._tabulate(degree, points, order=order)

    recurrence = expansions.ExpansionSet(cell, variant=variant)

    def get_dmats(*args, **kwargs):
        raise AssertionError("high-order derivatives should use recurrence tabulation")

    recurrence.get_dmats = get_dmats
    actual = recurrence._tabulate(degree, points, order=order)

    assert actual.keys() == expected.keys()
    for alpha in actual:
        assert numpy.allclose(actual[alpha], expected[alpha], atol=1E-10, rtol=1E-10)


@pytest.mark.parametrize("degree", [10])
def test_expansion_orthonormality(cell, degree):
    U = expansions.ExpansionSet(cell)
    rule = create_quadrature(cell, 2*degree)
    phi = U.tabulate(degree, rule.pts)
    qwts = rule.get_weights()
    results = numpy.dot(numpy.multiply(phi, qwts), phi.T)
    assert numpy.allclose(results, numpy.diag(numpy.diag(results)))
    assert numpy.allclose(numpy.diag(results), 1.0)


@pytest.mark.parametrize("degree", [10])
def test_bubble_duality(cell, degree):
    sd = cell.get_spatial_dimension()
    B = polynomial_set.make_bubbles(cell, degree, scale=None)
    D = polynomial_set.ONPolynomialSet(cell, degree-sd-1, variant="dual")

    Q = create_quadrature(cell, B.degree + D.degree)
    qpts, qwts = Q.get_points(), Q.get_weights()
    phi = B.tabulate(qpts)[(0,) * sd]
    phi_dual = D.tabulate(qpts)[(0,) * sd]

    pairing = numpy.dot(numpy.multiply(phi_dual, qwts), phi.T)
    ordering = numpy.argmax(numpy.abs(pairing), axis=0)
    assert numpy.array_equal(numpy.sort(ordering), numpy.arange(len(phi)))

    expected = numpy.eye(len(phi))
    assert numpy.allclose(pairing[ordering], expected)


@pytest.mark.parametrize("degree", [10])
def test_union_of_polysets(cell, degree):
    """ demonstrates that polysets don't need to have the same degree for union
    using RT space as an example"""

    sd = cell.get_spatial_dimension()
    k = degree
    vecPk = polynomial_set.ONPolynomialSet(cell, degree, (sd,))

    vec_Pkp1 = polynomial_set.ONPolynomialSet(cell, k + 1, (sd,), scale="orthonormal")

    dimPkp1 = expansions.polynomial_dimension(cell, k + 1)
    dimPk = expansions.polynomial_dimension(cell, k)
    dimPkm1 = expansions.polynomial_dimension(cell, k - 1)

    vec_Pk_indices = list(chain(*(range(i * dimPkp1, i * dimPkp1 + dimPk)
                                  for i in range(sd))))
    vec_Pk_from_Pkp1 = vec_Pkp1.take(vec_Pk_indices)

    Pkp1 = polynomial_set.ONPolynomialSet(cell, k + 1, scale="orthonormal")
    PkH = Pkp1.take(list(range(dimPkm1, dimPk)))

    Q = create_quadrature(cell, 2 * (k + 1))
    Qpts, Qwts = Q.get_points(), Q.get_weights()

    PkH_at_Qpts = PkH.tabulate(Qpts)[(0,) * sd]
    Pkp1_at_Qpts = Pkp1.tabulate(Qpts)[(0,) * sd]
    x = Qpts.T
    PkHx_at_Qpts = PkH_at_Qpts[:, None, :] * x[None, :, :]
    PkHx_coeffs = numpy.dot(numpy.multiply(PkHx_at_Qpts, Qwts), Pkp1_at_Qpts.T)
    PkHx = polynomial_set.PolynomialSet(cell, k, k + 1, vec_Pkp1.get_expansion_set(), PkHx_coeffs)

    same_deg = vec_Pk_from_Pkp1 + PkHx
    different_deg = vecPk + PkHx

    Q = create_quadrature(cell, 2*(degree))
    Qpts, _ = Q.get_points(), Q.get_weights()
    same_vals = same_deg.tabulate(Qpts)[(0,) * sd]
    diff_vals = different_deg.tabulate(Qpts)[(0,) * sd]
    assert numpy.allclose(same_vals - diff_vals, 0)


@pytest.mark.parametrize("sd", (1, 2, 3))
@pytest.mark.parametrize("macro", (False, True))
@pytest.mark.parametrize("variant, shape", [(None, ()), (None, (2,)), ("bubble", ())])
@pytest.mark.parametrize("order", (0, 1, 4))
def test_tabulate_points_with_extra_axes(sd, macro, variant, shape, order):
    """The axes of the points become the trailing axes of the tabulation."""
    cell = reference_element.ufc_simplex(sd)
    if macro:
        cell = AlfeldSplit(cell)
    poly_set = polynomial_set.ONPolynomialSet(cell, 3, shape=shape, variant=variant)
    points = numpy.random.default_rng(0).random((4, 5, sd)) / (sd + 1)
    table = poly_set.tabulate(points, order)
    flat_table = poly_set.tabulate(points.reshape(-1, sd), order)
    for alpha in flat_table:
        assert table[alpha].shape == (*flat_table[alpha].shape[:-1], 4, 5)
        assert numpy.allclose(table[alpha].reshape(flat_table[alpha].shape), flat_table[alpha])


@pytest.mark.parametrize("degree", [0, 1, 5])
@pytest.mark.parametrize("split", [False, True])
def test_coordinate_multiplication(cell, degree, split):
    if split:
        cell = AlfeldSplit(reference_element.ufc_simplex(cell.get_spatial_dimension()))
    dim = cell.get_spatial_dimension()
    U = expansions.ExpansionSet(cell)
    for c, vertices in cell.get_topology()[dim].items():
        pts = numpy.array(reference_element.make_lattice(cell.get_vertices_of_subcomplex(vertices),
                                                         degree+dim+2, interior=1))
        inputs = U.tabulate(degree, pts)[U.get_cell_node_map(degree)[c]]
        outputs = U.tabulate(degree+1, pts)[U.get_cell_node_map(degree+1)[c]]
        products = U.get_xmats(degree, cell=c).transpose(0, 2, 1) @ outputs
        numpy.testing.assert_allclose(products, pts.T[:, None, :] * inputs, atol=1e-12)


@pytest.mark.parametrize("degree", [1, 3])
def test_raviart_thomas_radial_polynomials(cell, degree):
    dim = cell.get_spatial_dimension()
    pts = create_quadrature(cell, 2*degree).get_points()
    basis = RTSpace(cell, degree).tabulate(pts)[(0,) * dim]
    modes = expansions.ExpansionSet(cell).tabulate(degree-1, pts)
    radial = modes[:, None, :] * pts.T
    matrix = basis.reshape(len(basis), -1).T
    target = radial.reshape(len(radial), -1).T
    coeffs, *_ = numpy.linalg.lstsq(matrix, target, rcond=None)
    numpy.testing.assert_allclose(matrix @ coeffs, target, atol=1e-12)


@pytest.mark.parametrize("degree", [0, 1, 5])
@pytest.mark.parametrize("variant", [None, "bubble", "dual"])
def test_derivative_matrices(cell, degree, variant):
    dim = cell.get_spatial_dimension()
    cell = AlfeldSplit(reference_element.ufc_simplex(dim))
    U = expansions.ExpansionSet(cell, variant=variant)
    if degree == 0:
        numpy.testing.assert_array_equal(U.get_dmats(degree), numpy.zeros((dim, 1, 1)))
        return
    for c, vertices in cell.get_topology()[dim].items():
        pts = reference_element.make_lattice(cell.get_vertices_of_subcomplex(vertices),
                                             degree+dim+2, interior=1)
        values, gradients = U.tabulate_jet(degree, pts)
        rows = U.get_cell_node_map(degree)[c]
        D = U.get_dmats(degree, cell=c)
        numpy.testing.assert_allclose(D.transpose(0, 2, 1) @ values[rows],
                                      gradients[rows].transpose(2, 0, 1), atol=1e-10)


@pytest.mark.parametrize("variant", [None, "bubble", "dual"])
def test_derivative_matrices_high_degree(variant):
    degree = 32
    cell = reference_element.ufc_simplex(2)
    U = expansions.ExpansionSet(cell, variant=variant)
    rule = create_quadrature(cell, 2*degree)
    values, gradients = U.tabulate_jet(degree, rule.get_points())
    weighted = values * rule.get_weights()
    expected = weighted @ gradients.transpose(2, 1, 0)
    actual = (weighted @ values.T) @ U.get_dmats(degree)
    numpy.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12 * abs(expected).max())


@pytest.mark.parametrize("degree", [0, 4])
def test_coordinate_product_rule(cell, degree):
    U = expansions.ExpansionSet(cell)
    X = U.get_xmats(degree)
    D = U.get_dmats(degree)
    Dnext = U.get_dmats(degree+1)
    inclusion = numpy.eye(*X.shape[1:])
    for i, (d, dnext) in enumerate(zip(D, Dnext)):
        for j, x in enumerate(X):
            numpy.testing.assert_allclose(dnext @ x - x @ d, (i == j) * inclusion, atol=1e-12)


@pytest.mark.parametrize("degree", [0, 4])
@pytest.mark.parametrize("cell", [reference_element.UFCQuadrilateral(), reference_element.UFCHexahedron(),
                                  reference_element.TensorProductCell(reference_element.default_simplex(1),
                                                                      reference_element.UFCInterval())])
def test_hypercube_coordinate_multiplication(cell, degree):
    U = expansions.HypercubeExpansionSet(cell)
    pts = create_quadrature(cell, 2*degree+2).get_points()
    products = U.get_xmats(degree).transpose(0, 2, 1) @ U.tabulate(degree+1, pts)
    numpy.testing.assert_allclose(products, pts.T[:, None, :] * U.tabulate(degree, pts), atol=1e-13)
