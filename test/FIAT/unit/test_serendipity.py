from math import comb

from FIAT.reference_element import (
    UFCQuadrilateral, UFCHexahedron, UFCInterval, TensorProductCell)
from FIAT import (BrezziDouglasMariniCubeEdge, BrezziDouglasMariniCubeFace, Serendipity,
                  TrimmedSerendipityCurl, TrimmedSerendipityDiv, TrimmedSerendipityEdge,
                  TrimmedSerendipityFace, create_quadrature)
import pytest
import numpy as np
import sympy


def test_serendipity_derivatives():
    cell = UFCQuadrilateral()
    S = Serendipity(cell, 2)

    x = sympy.DeferredVector("X")
    X, Y = x[0], x[1]
    basis_functions = [
        (1 - X)*(1 - Y),
        Y*(1 - X),
        X*(1 - Y),
        X*Y,
        Y*(1 - X)*(Y - 1),
        X*Y*(Y - 1),
        X*(1 - Y)*(X - 1),
        X*Y*(X - 1),
    ]
    points = [[0.5, 0.5], [0.25, 0.75]]
    for alpha, actual in S.tabulate(2, points).items():
        expect = list(sympy.diff(basis, *zip([X, Y], alpha))
                      for basis in basis_functions)
        expect = list([basis.subs(dict(zip([X, Y], point)))
                       for point in points]
                      for basis in expect)
        assert actual.shape == (8, 2)
        assert np.allclose(np.asarray(expect, dtype=float),
                           actual.reshape(8, 2))


def test_dual_tensor_versus_ufc():
    K0 = UFCQuadrilateral()
    ell = UFCInterval()
    K1 = TensorProductCell(ell, ell)
    S0 = Serendipity(K0, 2)
    S1 = Serendipity(K1, 2)
    # since both elements go through the flattened cell to produce the
    # dual basis, they ought to do *exactly* the same calculations and
    # hence form exactly the same nodes.
    for i in range(S0.space_dimension()):
        assert S0.dual.nodes[i].pt_dict == S1.dual.nodes[i].pt_dict


def test_trimmed_serendipity_edge_basis_is_independent():
    element = TrimmedSerendipityEdge(UFCHexahedron(), 3)
    n = element.space_dimension()
    points = np.random.default_rng(0).random((n, 3))
    values = element.tabulate(0, points)[0, 0, 0]
    assert np.linalg.matrix_rank(values.reshape(n, -1)) == n


@pytest.mark.parametrize("degree", [4, 5, 6])
def test_trimmed_serendipity_edge_entity_dofs(degree):
    element = TrimmedSerendipityEdge(UFCHexahedron(), degree)
    dofs = [i for entities in element.entity_dofs().values() for ids in entities.values() for i in ids]
    assert sorted(dofs) == list(range(element.space_dimension()))


@pytest.mark.parametrize("family", [TrimmedSerendipityEdge, TrimmedSerendipityCurl,
                                    TrimmedSerendipityDiv, TrimmedSerendipityFace,
                                    BrezziDouglasMariniCubeEdge, BrezziDouglasMariniCubeFace])
def test_quadrilateral_moments_are_dual_to_tabulation(family):
    element = family(UFCQuadrilateral(), 3)
    rows = []
    for node in element.dual_basis():
        points, weights = node.get_order_tensors(0)
        values = element.tabulate(0, points)[0, 0]
        rows.append(np.einsum("ij,kij->k", weights, values))
    np.testing.assert_allclose(rows, np.eye(element.space_dimension()), atol=1e-12)


@pytest.mark.parametrize("cell", [UFCQuadrilateral(), UFCHexahedron()])
@pytest.mark.parametrize("family", [TrimmedSerendipityCurl, TrimmedSerendipityDiv])
def test_trimmed_serendipity_reproduces_koszul_fields(cell, family):
    element = family(cell, 4)

    def field(x):
        # Apply kappa to a homogeneous cubic form.
        v = np.array(x)
        if family == TrimmedSerendipityCurl:
            v[:] = 0
            v[:2] = -x[1], x[0]
        return v * x[0]**2 * x[1]

    coefficients = [node(field) for node in element.dual_basis()]
    points = create_quadrature(cell, 2*element.degree()).get_points()
    values = element.tabulate(0, points)[(0,) * cell.get_spatial_dimension()]
    actual = np.einsum("i,ijk->jk", coefficients, values)
    np.testing.assert_allclose(actual, field(points.T), atol=1e-12)


@pytest.mark.parametrize("degree", [1, 3])
@pytest.mark.parametrize("cell,family,shift", [(UFCQuadrilateral(), TrimmedSerendipityCurl, 0),
                                               (UFCHexahedron(), TrimmedSerendipityCurl, 0),
                                               (UFCQuadrilateral(), BrezziDouglasMariniCubeEdge, 1)])
def test_serendipity_gradients_span_curl_kernel(cell, family, shift, degree):
    S = Serendipity(cell, degree + shift)
    V = family(cell, degree)
    dim = cell.get_spatial_dimension()
    points = create_quadrature(cell, 2*V.degree()).get_points()
    scalar = S.tabulate(1, points)
    vector = V.tabulate(1, points)
    directions = [tuple(axis) for axis in np.eye(dim, dtype=int)]
    gradients = np.stack([scalar[a] for a in directions], axis=1)
    curls = np.concatenate([vector[directions[i]][:, j] - vector[directions[j]][:, i]
                            for i in range(dim) for j in range(i+1, dim)], axis=1)
    values = vector[(0,) * dim]
    combined = np.concatenate((values, gradients))
    assert np.linalg.matrix_rank(combined.reshape(len(combined), -1)) == V.space_dimension()
    assert V.space_dimension() - np.linalg.matrix_rank(curls) == S.space_dimension() - 1


def test_trimmed_serendipity_face_requires_quadrilateral():
    with pytest.raises(ValueError, match="quadrilateral"):
        TrimmedSerendipityFace(UFCHexahedron(), 1)


@pytest.mark.parametrize("family", [TrimmedSerendipityCurl, TrimmedSerendipityEdge, BrezziDouglasMariniCubeEdge])
def test_tangential_edge_moments(family):
    cell = UFCQuadrilateral()
    element = family(cell, 3)
    vertices = np.array(cell.get_vertices())
    for e, ids in element.entity_dofs()[1].items():
        a, b = vertices[list(cell.get_topology()[1][e])]
        tangent = b - a
        # Integrate the constant tangential moment of a quadratic trace.
        moment = element.dual_basis()[ids[0]]
        assert np.isclose(moment(lambda x: tangent * np.dot(x - a, tangent)**2), 1/3)


@pytest.mark.parametrize("family", [TrimmedSerendipityDiv, TrimmedSerendipityFace, BrezziDouglasMariniCubeFace])
def test_normal_edge_moments(family):
    cell = UFCQuadrilateral()
    element = family(cell, 3)
    vertices = np.array(cell.get_vertices())
    for e, ids in element.entity_dofs()[1].items():
        a, b = vertices[list(cell.get_topology()[1][e])]
        dx, dy = b - a
        normal = np.array([-dy, dx])
        moment = element.dual_basis()[ids[0]]
        assert np.isclose(moment(lambda x: normal), 1)


def test_normal_face_moments_follow_facet_orientation():
    cell = UFCHexahedron()
    element = TrimmedSerendipityDiv(cell, 1)
    vertices = np.array(cell.get_vertices())
    for f, ids in element.entity_dofs()[2].items():
        a, b, c, _ = vertices[list(cell.get_topology()[2][f])]
        normal = np.cross(c - a, b - a)
        moment = element.dual_basis()[ids[0]]
        assert np.isclose(moment(lambda x: normal), 1)


@pytest.mark.parametrize("degree", [4, 5, 6, 7])
def test_trimmed_serendipity_curl_interior_dimension(degree):
    element = TrimmedSerendipityCurl(UFCHexahedron(), degree)
    # Count [P_{r-5}]^3 plus curl [H_{r-3}]^3 modulo the gradients of H_{r-2}.
    expected = 3*comb(degree-2, 3) + 3*comb(degree-1, 2) - comb(degree, 2)
    assert len(element.entity_dofs()[3][0]) == expected


def test_trimmed_serendipity_curl_interior_tangential_trace():
    cell = UFCHexahedron()
    element = TrimmedSerendipityCurl(cell, 6)
    interior = element.entity_dofs()[3][0]
    points = create_quadrature(cell.construct_subelement(2), 2*element.degree()).get_points()
    for f in cell.get_topology()[2]:
        normal = cell.compute_reference_normal(2, f)
        values = element.tabulate(0, points, entity=(2, f))[0, 0, 0]
        np.testing.assert_allclose(np.cross(values[interior], normal, axisa=1), 0, atol=1e-13)


@pytest.mark.parametrize("family", [TrimmedSerendipityEdge, TrimmedSerendipityDiv,
                                    BrezziDouglasMariniCubeEdge, BrezziDouglasMariniCubeFace])
def test_moment_element_product_cell_tabulation(family):
    cell = TensorProductCell(UFCInterval(), UFCInterval())
    points = [[0.2, 0.3], [0.4, 0.5]]
    expected = family(UFCQuadrilateral(), 3).tabulate(1, points)
    for alpha, values in family(cell, 3).tabulate(1, points).items():
        np.testing.assert_allclose(values, expected[alpha])
