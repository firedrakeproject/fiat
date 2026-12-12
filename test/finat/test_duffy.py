import FIAT
import gem
import numpy
import pytest
from gem.interpreter import evaluate

import finat
from finat.point_set import (CollapsedTensorProductPointSet, PointSet,
                             PointSingleton, UnknownPointSet)
from finat.quadrature import make_quadrature


def legendre(cell, degree):
    return finat.Legendre(cell, degree)


def integrated_legendre(cell, degree):
    return finat.IntegratedLegendre(cell, degree)


def tabulate(table, ps):
    """Interpret a tabulation as an array (point, basis function)."""
    result, = evaluate([table])
    return result.broadcast(ps.indices).reshape(-1, table.shape[0])


def collapsed_point_set(sd):
    # Unequal point counts per axis, including the collapsed vertices and edges at eta = 1
    return CollapsedTensorProductPointSet([PointSet(numpy.linspace(0, 1, 3 + q)[:, None])
                                           for q in range(sd)])


@pytest.mark.parametrize("element", [legendre, integrated_legendre, finat.Bernstein])
@pytest.mark.parametrize("degree", [1, 4, 6])
@pytest.mark.parametrize("sd", [1, 2, 3])
def test_duffy_basis_evaluation(sd, degree, element):
    """Values, gradients and their contractions agree with the ordinary evaluation."""
    fe = element(FIAT.ufc_simplex(sd), degree)
    ps = collapsed_point_set(sd)
    dense_ps = PointSet(ps.points)
    with numpy.errstate(divide="raise", invalid="raise"):
        result = fe.basis_evaluation(1, ps)
    expected = fe.basis_evaluation(1, dense_ps)
    assert result.keys() == expected.keys()

    rng = numpy.random.default_rng(262)
    coefficients = rng.random(fe.space_dimension())
    weights = rng.random(len(ps.points))
    r = gem.Index(extent=fe.space_dimension())
    for alpha in expected:
        # A cellwise constant tabulation has no point index
        values = numpy.broadcast_to(tabulate(expected[alpha], dense_ps), (len(ps.points), fe.space_dimension()))
        assert numpy.allclose(tabulate(result[alpha], ps), values, rtol=1E-12, atol=1E-12)

        # The action on coefficients, and the transpose action on point data
        action = gem.IndexSum(gem.Product(gem.Indexed(gem.Literal(coefficients), (r,)),
                                          gem.Indexed(result[alpha], (r,))), (r,))
        action, = evaluate([gem.optimise.contraction(action)])
        assert numpy.allclose(action.broadcast(ps.indices).reshape(-1), values @ coefficients)

        data = gem.Indexed(gem.Literal(weights.reshape([i.extent for i in ps.indices])), ps.indices)
        transpose = gem.IndexSum(gem.Product(data, gem.Indexed(result[alpha], (r,))), ps.indices)
        transpose, = evaluate([gem.ComponentTensor(gem.optimise.contraction(transpose), (r,))])
        assert numpy.allclose(transpose.arr, weights @ values)


def test_duffy_domain() -> None:
    cell = FIAT.ufc_simplex(2)
    element = finat.Legendre(cell, 2)
    ps = collapsed_point_set(2)
    with pytest.raises(ValueError):
        element.duffy_evaluation(-1, ps)
    with pytest.raises(NotImplementedError):
        element.duffy_evaluation(2, ps)
    with pytest.raises(ValueError):
        element.duffy_evaluation(0, collapsed_point_set(1))
    with pytest.raises(NotImplementedError):
        finat.Bernstein(cell, 2, variant="alfeld").duffy_evaluation(0, ps)


@pytest.mark.parametrize("sd", [2, 3])
def test_duffy_singleton(sd):
    """A single point on an axis contributes a fixed point index."""
    fe = finat.Bernstein(FIAT.ufc_simplex(sd), 3)
    factors = [PointSet(numpy.linspace(0, 1, 4)[:, None]) for q in range(sd)]
    factors[-1] = PointSingleton(numpy.array([0.3]))
    ps = CollapsedTensorProductPointSet(factors)
    dense_ps = PointSet(ps.points)
    result = fe.basis_evaluation(1, ps)
    expected = fe.basis_evaluation(1, dense_ps)
    for alpha in expected:
        assert numpy.allclose(tabulate(result[alpha], ps), tabulate(expected[alpha], dense_ps))


@pytest.mark.parametrize("sd", [1, 2, 3])
def test_duffy_runtime_points(sd):
    """Collapsed points known at runtime are evaluated at their coordinates."""
    fe = finat.Bernstein(FIAT.ufc_simplex(sd), 3)
    eta = numpy.linspace(0, 1, 4)[:, None]
    X = gem.Variable("X", eta.shape)
    ps = CollapsedTensorProductPointSet([UnknownPointSet(X)] + [PointSet(eta) for q in range(1, sd)])
    numeric = CollapsedTensorProductPointSet([PointSet(eta) for q in range(sd)])
    result = fe.basis_evaluation(1, ps)
    expected = fe._element.tabulate(1, numeric.points)
    for alpha in expected:
        values, = evaluate([result[alpha]], bindings={X: eta})
        values = values.broadcast(ps.indices).reshape(-1, fe.space_dimension())
        assert numpy.allclose(values, expected[alpha].T)


def test_duffy_non_ufc_cell():
    """On another simplex, the collapsed points have their stated coordinates."""
    fe = finat.Bernstein(FIAT.reference_element.default_simplex(2), 1)
    ps = CollapsedTensorProductPointSet([PointSet([[0.2]]), PointSet([[0.2]])])
    assert numpy.allclose(ps.points, [[0.16, 0.20]])
    values = tabulate(fe.basis_evaluation(0, ps)[(0, 0)], ps)
    assert numpy.allclose(values, [[-0.18, 0.58, 0.60]])
    with pytest.raises(NotImplementedError, match="UFC"):
        fe.duffy_evaluation(1, ps)


@pytest.mark.parametrize("sd", [2, 3])
def test_duffy_fallback(sd):
    """Second derivatives, facets and macrocells use the ordinary evaluation."""
    cell = FIAT.ufc_simplex(sd)
    ps = collapsed_point_set(sd)
    dense_ps = PointSet(ps.points)
    for fe, order, entity in [(finat.Bernstein(cell, 3), 2, None),
                              (finat.Bernstein(cell, 3, variant="alfeld"), 1, None)]:
        result = fe.basis_evaluation(order, ps, entity=entity)
        expected = fe.basis_evaluation(order, dense_ps, entity=entity)
        for alpha in expected:
            assert numpy.allclose(tabulate(result[alpha], ps), tabulate(expected[alpha], dense_ps))

    fe = finat.Bernstein(cell, 3)
    facet_ps = collapsed_point_set(sd - 1)
    dense_ps = PointSet(facet_ps.points)
    result = fe.basis_evaluation(1, facet_ps, entity=(sd - 1, 0))
    expected = fe.basis_evaluation(1, dense_ps, entity=(sd - 1, 0))
    for alpha in expected:
        assert numpy.allclose(tabulate(result[alpha], facet_ps), tabulate(expected[alpha], dense_ps))


def test_duffy_tensor_product_cells():
    """The collapsed coordinates do not factor the coordinates of a square or a prism facet."""
    interval = finat.Lagrange(FIAT.ufc_simplex(1), 2)
    square = finat.TensorProductElement([interval, interval])
    ps = collapsed_point_set(2)
    dense_ps = PointSet(ps.points)
    result = square.basis_evaluation(1, ps)
    expected = square.basis_evaluation(1, dense_ps)
    for alpha in expected:
        assert numpy.allclose(tabulate(result[alpha], ps), tabulate(expected[alpha], dense_ps))

    prism = finat.TensorProductElement([finat.Bernstein(FIAT.ufc_simplex(2), 2), interval])
    for entity in [((2, 0), 0), ((2, 0), 1)]:
        result = prism.basis_evaluation(1, ps, entity=entity)
        expected = prism.basis_evaluation(1, dense_ps, entity=entity)
        for alpha in expected:
            assert numpy.allclose(tabulate(result[alpha], ps), tabulate(expected[alpha], dense_ps))


def test_duffy_point():
    """A point has no collapsed coordinates."""
    rule = make_quadrature(FIAT.ufc_simplex(0), 2, scheme="collapsed")
    assert isinstance(rule.point_set, PointSingleton)
    with pytest.raises(ValueError):
        CollapsedTensorProductPointSet([])
