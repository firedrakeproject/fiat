import pytest
import gem
import numpy
from gem.interpreter import evaluate


@pytest.fixture
def A():
    a = gem.Variable("a", ())
    b = gem.Variable("b", ())
    c = gem.Variable("c", ())
    d = gem.Variable("d", ())
    array = [[a, b], [c, d]]
    A = gem.ListTensor(array)
    return A


@pytest.fixture
def X():
    return gem.Variable("X", (2, 2))


def test_listtensor_from_indexed(X):
    k = gem.Index()
    elems = [gem.Indexed(X, (k, *i)) for i in numpy.ndindex(X.shape[1:])]
    tensor = gem.ListTensor(numpy.reshape(elems, X.shape[1:]))

    assert isinstance(tensor, gem.ComponentTensor)
    j = tensor.multiindex
    expected = gem.partial_indexed(X, (k,))
    expected = gem.ComponentTensor(gem.Indexed(expected, j), j)
    assert tensor == expected


def test_listtensor_from_fixed_indexed(A):
    elems = [gem.Indexed(A, i) for i in numpy.ndindex(A.shape)]
    tensor = gem.ListTensor(numpy.reshape(elems, A.shape))
    assert tensor == A


def test_listtensor_from_partial_indexed(A):
    elems = [gem.partial_indexed(A, i) for i in numpy.ndindex(A.shape[:1])]
    tensor = gem.ListTensor(elems)
    assert tensor == A


def test_nested_partial_indexed(A):
    i, j = gem.indices(2)
    B = gem.partial_indexed(gem.partial_indexed(A, (i,)), (j,))
    assert B == gem.Indexed(A, (i, j))


def test_componenttensor_from_indexed(A):
    i, j = gem.indices(2)
    Aij = gem.Indexed(A, (i, j))
    assert A == gem.ComponentTensor(Aij, (i, j))


def test_componenttensor_from_diagonal():
    i, = gem.indices(1)
    a = gem.Variable("a", (2,))
    b = gem.Variable("b", (2,))
    rows = gem.ListTensor([gem.Indexed(a, (i,)), gem.Indexed(b, (i,))])
    # Indexing rows on its diagonal, the index is bound by the ComponentTensor
    diagonal = gem.Indexed(rows, (i,))
    assert gem.ComponentTensor(diagonal, (i,)).free_indices == ()

    # Unrolling the trace substitutes the index in both slots
    expr, = gem.optimise.unroll_indexsum([gem.IndexSum(diagonal, (i,))],
                                         predicate=lambda index: True)
    result, = gem.optimise.remove_componenttensors([expr])
    assert result == gem.Sum(gem.Indexed(a, (0,)), gem.Indexed(b, (1,)))


def test_indexed_transpose(A):
    i, j = gem.indices(2)
    ATij = gem.Indexed(A.T, (i, j))
    Aji = gem.Indexed(A, (j, i))
    assert ATij == Aji

    i, = gem.indices(1)
    j = 1
    ATij = gem.Indexed(A.T, (i, j))
    Aji = gem.Indexed(A, (j, i))
    assert ATij == Aji

    i, j = (0, 1)
    ATij = gem.Indexed(A.T, (i, j))
    Aji = gem.Indexed(A, (j, i))
    assert ATij == Aji


def test_double_transpose(A):
    assert A.T.T == A


def test_flatten_indexsum(A):
    i, j = gem.indices(2)
    Aij = gem.Indexed(A, (i, j))

    result = gem.IndexSum(gem.IndexSum(Aij, (i,)), (j,))
    expected = gem.IndexSum(Aij, (i, j))
    assert result == expected


@pytest.mark.parametrize("shape", [(), (3,), (7, 2), (2, 3, 4)])
def test_constant_fold_zero_table(shape):
    """A Literal of any shape that holds only zeros folds to a Zero."""
    zeros = gem.Literal(numpy.zeros(shape))
    folded, = gem.optimise.constant_fold_zero([zeros])
    assert isinstance(folded, gem.Zero)
    assert folded.shape == shape


def test_constant_fold_zero_keeps_nonzero_table():
    """A Literal that holds a nonzero entry stays a Literal."""
    array = numpy.zeros((7, 2))
    array[3, 1] = 1.0
    literal = gem.Literal(array)
    folded, = gem.optimise.constant_fold_zero([literal])
    assert folded == literal


def test_constant_fold_zero_removes_product():
    """Folding a zero table removes the expression that it multiplies."""
    i, j = gem.indices(2)
    zeros = gem.Indexed(gem.Literal(numpy.zeros((7, 2))), (i, j))
    other = gem.Indexed(gem.Variable("v", (7, 2)), (i, j))
    folded, = gem.optimise.constant_fold_zero([gem.Product(zeros, other)])
    assert isinstance(folded, gem.Zero)


def test_factorise_list_tensors_preserves_value():
    i = gem.Index(extent=3)
    k = gem.Index(extent=2)
    c = gem.Indexed(gem.Literal([2.0, 3.0]), (k,))
    x = gem.Variable("x", (2,))
    table = gem.ListTensor([c * x[0], gem.Zero(), c * x[1]])
    expression = gem.Indexed(table, (i,))
    factorised, = gem.optimise.factorise_list_tensors([expression])

    bindings = {x: numpy.array([5.0, 7.0])}
    expected, actual = evaluate([expression, factorised], bindings=bindings)
    numpy.testing.assert_array_equal(actual.broadcast(expected.fids), expected.arr)


@pytest.mark.parametrize("operator", ["<", "=="])
def test_select_comparison(operator):
    """Select facet comparisons through the operands of their common operator."""
    x = gem.Variable("x", ())
    facet = gem.Index(extent=3)
    tests = [gem.Comparison(operator, x, gem.Literal(value)) for value in (-1, 0, 1)]
    selected = gem.select_expression(tests, facet)
    bindings = {x: numpy.asarray(0.)}
    actual, = evaluate([selected], bindings)
    expected = evaluate(tests, bindings)
    numpy.testing.assert_array_equal(actual.arr, [e.arr for e in expected])
