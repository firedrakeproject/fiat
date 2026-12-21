from FIAT.reference_element import (
    UFCQuadrilateral, UFCHexahedron, UFCInterval, TensorProductCell)
from FIAT import Serendipity, TrimmedSerendipityCurl, TrimmedSerendipityEdge, TrimmedSerendipityFace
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


@pytest.mark.parametrize("family", [TrimmedSerendipityEdge, TrimmedSerendipityCurl])
@pytest.mark.parametrize("degree", [1, 3])
def test_trimmed_serendipity_contravariant_rotation(family, degree):
    cell = UFCQuadrilateral()
    points = [[0.25, 0.5], [0.75, 0.125]]
    edge = family(cell, degree).tabulate(1, points)
    face = TrimmedSerendipityFace(cell, degree).tabulate(1, points)
    for alpha, values in edge.items():
        expected = np.stack((-values[:, 1], values[:, 0]), axis=1)
        np.testing.assert_allclose(face[alpha], expected, atol=1e-12)


def test_trimmed_serendipity_face_requires_quadrilateral():
    with pytest.raises(ValueError, match="quadrilateral"):
        TrimmedSerendipityFace(UFCHexahedron(), 1)
