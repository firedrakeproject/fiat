import gem
import numpy
import pytest
from FIAT.reference_element import default_simplex, symmetric_simplex, ufc_simplex
from gem.interpreter import evaluate
from gem.node import traversal

import finat
from finat.point_set import (CollapsedTensorProductPointSet, PointSet,
                             PointSingleton, UnknownPointSet)
from finat.quadrature import make_quadrature


def tabulate(table, ps):
    """Interpret a tabulation as an array (point, basis function)."""
    result, = evaluate([table])
    return result.broadcast(ps.indices).reshape(-1, table.shape[0])


def collapsed_point_set(sd):
    # Different point counts distinguish the axes. The endpoint eta = 1
    # includes collapsed vertices and edges.
    return CollapsedTensorProductPointSet([PointSet(numpy.linspace(0, 1, 3 + q)[:, None])
                                           for q in range(sd)])


@pytest.mark.parametrize("element", [finat.Legendre, finat.IntegratedLegendre, finat.Bernstein])
@pytest.mark.parametrize("degree", [1, 4, 6])
@pytest.mark.parametrize("sd", [1, 2, 3])
def test_duffy_basis_evaluation(sd, degree, element):
    """Values, gradients and their contractions agree with the ordinary evaluation."""
    fe = element(ufc_simplex(sd), degree)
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
        # A cellwise constant has no point index.
        values = numpy.broadcast_to(tabulate(expected[alpha], dense_ps), (len(ps.points), fe.space_dimension()))
        assert numpy.allclose(tabulate(result[alpha], ps), values, rtol=1E-12, atol=1E-12)

        # Check the action on coefficients and the transpose action on point data.
        action = gem.IndexSum(gem.Product(gem.Indexed(gem.Literal(coefficients), (r,)),
                                          gem.Indexed(result[alpha], (r,))), (r,))
        action, = evaluate([gem.optimise.contraction(action)])
        assert numpy.allclose(action.broadcast(ps.indices).reshape(-1), values @ coefficients, rtol=1e-12, atol=1e-12)

        data = gem.Indexed(gem.Literal(weights.reshape([i.extent for i in ps.indices])), ps.indices)
        transpose = gem.IndexSum(gem.Product(data, gem.Indexed(result[alpha], (r,))), ps.indices)
        transpose, = evaluate([gem.ComponentTensor(gem.optimise.contraction(transpose), (r,))])
        assert numpy.allclose(transpose.arr, weights @ values, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("sd", [2, 3])
def test_duffy_values_share_gradient_reductions(sd):
    """Values and gradients share the innermost sums."""
    fe = finat.Legendre(ufc_simplex(sd), 4)
    result = fe.basis_evaluation(1, collapsed_point_set(sd))
    r = gem.Index(extent=fe.space_dimension())
    w = gem.Variable("w", (fe.space_dimension(),))

    def innermost_sums(alphas):
        actions = [gem.optimise.contraction(gem.IndexSum(w[r] * gem.Indexed(result[alpha], (r,)), (r,)))
                   for alpha in alphas]
        return {node for node in traversal(actions) if isinstance(node, gem.IndexSum)
                and not any(isinstance(child, gem.IndexSum) for child in traversal(node.children))}

    value = (0,) * sd
    sums = innermost_sums([value])
    assert sums
    assert sums <= innermost_sums(alpha for alpha in result if alpha != value)


@pytest.mark.parametrize("element", [finat.Legendre, finat.Bernstein])
@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("sd", [2, 3])
def test_duffy_factors_vanish_outside_lattice(sd, order, element):
    """Summing over the enclosing box gives the same result as summing over the lattice."""
    degree = 2
    fe = element(ufc_simplex(sd), degree)
    ps = collapsed_point_set(sd)
    _, axes = finat.duffy._collapse(degree, ps.factors)
    if element is finat.Bernstein:
        factors = [finat.duffy._bernstein(axes)]
    else:
        value, derivatives = finat.duffy._dubiner(axes, order, fe._element.get_nodal_basis().get_expansion_set())
        factors = [value, *derivatives]
    lattice = tuple(axis.index for axis in axes)
    outside = numpy.indices((degree + 1,) * sd).sum(axis=0) > degree
    for factor in factors:
        values, = evaluate([factor])
        assert numpy.all(values.broadcast(lattice + ps.indices)[outside] == 0)


def test_duffy_negative_order():
    fe = finat.Legendre(ufc_simplex(2), 2)
    with pytest.raises(ValueError, match="order"):
        fe.basis_evaluation(-1, collapsed_point_set(2))


def test_duffy_wrong_dimension():
    fe = finat.Legendre(ufc_simplex(2), 2)
    with pytest.raises(ValueError, match="Expected 2 collapsed coordinates"):
        fe.basis_evaluation(0, collapsed_point_set(1))


@pytest.mark.parametrize("element", [finat.Legendre, finat.IntegratedLegendre, finat.Bernstein])
@pytest.mark.parametrize("sd", [2, 3])
@pytest.mark.parametrize("axis", [0, -1])
def test_duffy_singleton(axis, sd, element):
    """A single point on an axis contributes a fixed point index."""
    fe = element(ufc_simplex(sd), 3)
    factors = [PointSet(numpy.linspace(0, 1, 4)[:, None]) for q in range(sd)]
    factors[axis] = PointSingleton(numpy.array([0.3]))
    ps = CollapsedTensorProductPointSet(factors)
    dense_ps = PointSet(ps.points)
    result = fe.basis_evaluation(1, ps)
    expected = fe.basis_evaluation(1, dense_ps)
    for alpha in expected:
        numpy.testing.assert_allclose(tabulate(result[alpha], ps), tabulate(expected[alpha], dense_ps),
                                      rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("simplex", [ufc_simplex, symmetric_simplex])
@pytest.mark.parametrize("sd", [1, 2, 3])
def test_duffy_runtime_points(sd, simplex):
    """Collapsed points known at runtime are evaluated at their coordinates."""
    cell = simplex(sd)
    fe = finat.Bernstein(cell, 3)
    eta = numpy.linspace(0, 1, 4)[:, None]
    X = gem.Variable("X", eta.shape)
    factors = [UnknownPointSet(X)] + [PointSet(eta) for q in range(1, sd)]
    ps = CollapsedTensorProductPointSet(factors, ref_el=cell)
    numeric = CollapsedTensorProductPointSet([PointSet(eta) for q in range(sd)], ref_el=cell)
    result = fe.basis_evaluation(1, ps)
    expected = fe._element.tabulate(1, numeric.points)
    for alpha in expected:
        values, = evaluate([result[alpha]], bindings={X: eta})
        values = values.broadcast(ps.indices).reshape(-1, fe.space_dimension())
        assert numpy.allclose(values, expected[alpha].T)


@pytest.mark.parametrize("element", [finat.Legendre, finat.IntegratedLegendre, finat.Bernstein])
@pytest.mark.parametrize("simplex", [default_simplex, symmetric_simplex])
@pytest.mark.parametrize("sd", [1, 2, 3])
def test_duffy_reference_simplex(sd, simplex, element):
    """The factorised gradients are in the coordinates of the reference simplex."""
    cell = simplex(sd)
    fe = element(cell, 3)
    ps = make_quadrature(cell, 5, scheme="collapsed").point_set
    result = fe.basis_evaluation(1, ps)
    expected = fe.fiat_equivalent.tabulate(1, ps.points)
    for alpha, values in expected.items():
        assert any(isinstance(node, gem.IndexSum) for node in traversal([result[alpha]]))
        numpy.testing.assert_allclose(tabulate(result[alpha], ps), values.T, atol=1e-12)


def test_duffy_unit_simplex_omits_zero_products():
    """The identity coordinate map contributes no products with literal zeros."""
    cell = ufc_simplex(3)
    ps = make_quadrature(cell, 5, scheme="collapsed").point_set
    tables = finat.Legendre(cell, 3).basis_evaluation(1, ps)
    for node in traversal([ps.expression, *tables.values()]):
        if isinstance(node, gem.Product):
            assert all(child.value != 0 for child in node.children if isinstance(child, gem.Literal))


def test_duffy_mismatched_simplex():
    """Evaluate at the given points even when the two reference simplices differ."""
    fe = finat.Bernstein(default_simplex(2), 1)
    ps = CollapsedTensorProductPointSet([PointSet([[0.2]]), PointSet([[0.2]])])
    assert numpy.allclose(ps.points, [[0.16, 0.20]])
    values = tabulate(fe.basis_evaluation(0, ps)[(0, 0)], ps)
    assert numpy.allclose(values, [[-0.18, 0.58, 0.60]])


@pytest.mark.parametrize("sd", [2, 3])
def test_duffy_fallback(sd):
    """Second derivatives, facets and macrocells use the ordinary evaluation."""
    cell = ufc_simplex(sd)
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
    """Compare collapsed and ordinary point sets on a square and on triangular prism facets."""
    interval = finat.Lagrange(ufc_simplex(1), 2)
    square = finat.TensorProductElement([interval, interval])
    ps = collapsed_point_set(2)
    dense_ps = PointSet(ps.points)
    result = square.basis_evaluation(1, ps)
    expected = square.basis_evaluation(1, dense_ps)
    for alpha in expected:
        assert numpy.allclose(tabulate(result[alpha], ps), tabulate(expected[alpha], dense_ps))

    prism = finat.TensorProductElement([finat.Bernstein(ufc_simplex(2), 2), interval])
    for entity in [((2, 0), 0), ((2, 0), 1)]:
        result = prism.basis_evaluation(1, ps, entity=entity)
        expected = prism.basis_evaluation(1, dense_ps, entity=entity)
        for alpha in expected:
            assert numpy.allclose(tabulate(result[alpha], ps), tabulate(expected[alpha], dense_ps))


def test_duffy_point():
    """A point has no collapsed coordinates."""
    rule = make_quadrature(ufc_simplex(0), 2, scheme="collapsed")
    assert isinstance(rule.point_set, PointSingleton)
    with pytest.raises(ValueError):
        CollapsedTensorProductPointSet([])
