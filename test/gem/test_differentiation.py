import numpy as np
import pytest

import gem
from gem.differentiation import differentiate
from gem.interpreter import evaluate


def test_rational_derivative():
    x = gem.Variable("x", ())
    y = gem.Variable("y", ())
    expr = x**2 * y / (x + y)
    dx = differentiate(x)
    derivative = dx(expr)
    a, b = 2., 3.
    value, = evaluate([derivative], bindings={x: np.array(a), y: np.array(b)})
    assert np.isclose(value.arr, a*b*(a + 2*b)/(a + b)**2)


def test_mixed_derivative():
    x = gem.Variable("x", ())
    y = gem.Variable("y", ())
    expr = gem.ListTensor([(x + y)**-1, x*y, x])
    dx, dy = map(differentiate, (x, y))
    mixed = dy(dx(expr))
    a, b = 2., 3.
    value, = evaluate([mixed], bindings={x: np.array(a), y: np.array(b)})
    np.testing.assert_allclose(value.arr, [2/(a + b)**3, 1, 0])


@pytest.mark.parametrize("power", [0, 1, 2])
def test_power_derivative_at_zero(power):
    x = gem.Variable("x", ())
    dx = differentiate(x)
    derivative = dx(x**power)
    value, = evaluate([derivative], bindings={x: np.array(0.)})
    assert value.arr == (power == 1)


def test_variable_exponent():
    x = gem.Variable("x", ())
    with pytest.raises(NotImplementedError, match="constant exponent"):
        differentiate(x)(x**x)


def test_tensor_variable():
    x = gem.Variable("x", (2,))
    with pytest.raises(ValueError, match="scalar GEM variable"):
        differentiate(x)
