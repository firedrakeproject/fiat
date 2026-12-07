import pytest
import gem
import numpy

from gem.node import traversal
from gem.interpreter import evaluate
from gem.optimise import (
    cancel_indirect_deltas,
    contraction,
    distribute_sum,
)
from gem.refactorise import (ATOMIC, COMPOUND, OTHER,
                             collect_monomials)
from gem.gem import jagged_lattice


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


def test_compact_simplex_lattice_product():
    """Compact independent simplex lattices and preserve lexicographic rank."""
    p = gem.JaggedIndex(extent=4)
    q = gem.JaggedIndex(extent=4, parents=(p,))
    r = gem.JaggedIndex(extent=4)
    s = gem.JaggedIndex(extent=4, parents=(r,))

    shape, layout = gem.compact_index_layout((p, q, r, s))

    assert shape == (10, 10)
    assert layout == ((p, q), (r, s))
    # A lattice filling its box gains nothing from a rank lookup.
    assert gem.compact_index_layout((p,)) == ((4,), (p,))

    # Ranks agree with the order in which FlattenedTensor flattens.
    ranks = gem.simplex_lattice_ranks((p, q))
    points = jagged_lattice((p, q))
    assert [int(ranks[tuple(point)]) for point in points] == list(range(10))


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


def test_selective_distribution():
    a = gem.Variable("a", ())
    b = gem.Variable("b", ())
    c = gem.Variable("c", ())
    i = gem.Index(extent=2)
    p = gem.Index(extent=1)
    row = gem.VariableIndex(gem.Indexed(
        gem.Literal([0], dtype=gem.uint_type), (p,)))
    delta = gem.Delta(i, row)
    common = gem.Sum(a, b)
    expression = gem.Product(common, gem.Sum(c, delta))

    terms = distribute_sum(
        expression, predicate=lambda node: isinstance(node, gem.Delta))

    assert len(terms) == 2
    assert all(common in set(traversal((term,))) for term in terms)


def test_collect_monomials_preserves_linear_maps():
    """Keep finite element linear maps intact during factorization."""
    i = gem.Index(extent=2)
    j = gem.Index(extent=2)
    left = gem.Sum(
        gem.Indexed(gem.Literal([1.0, 2.0]), (i,)),
        gem.Indexed(gem.Literal([3.0, 5.0]), (i,)))
    right = gem.Sum(
        gem.Indexed(gem.Literal([7.0, 11.0]), (j,)),
        gem.Indexed(gem.Literal([13.0, 17.0]), (j,)))
    expression = left * right
    linear_indices = frozenset((i, j))

    def classifier(node: gem.Node) -> str:
        support = linear_indices.intersection(node.free_indices)
        if not support:
            return OTHER
        if isinstance(node, gem.Indexed):
            return ATOMIC
        return COMPOUND

    monomial_sum, = collect_monomials(
        (expression,), classifier, linear_indices)

    monomial, = tuple(monomial_sum)
    assert frozenset(monomial.atomics) == frozenset((left, right))
    expected, = evaluate([gem.ComponentTensor(expression, (i, j))])
    actual, = evaluate([gem.ComponentTensor(
        gem.IndexSum(gem.Product(*monomial.atomics, monomial.rest), monomial.sum_indices), (i, j))])
    assert numpy.array_equal(actual.arr, expected.arr)


def test_constant_variable_index():
    index = gem.VariableIndex(gem.Literal(1, dtype=gem.uint_type))
    assert index == 1


def test_delta_elimination_preserves_indirect_free_index():
    i = gem.Index(extent=4)
    k = gem.Index(extent=2)
    entries = numpy.array([1, 3], dtype=gem.uint_type)
    indirect = gem.VariableIndex(gem.Indexed(
        gem.Literal(entries, dtype=gem.uint_type), (k,)))
    values = gem.Literal([2.0, 3.0, 5.0, 7.0])
    expression = gem.IndexSum(
        gem.Delta(i, indirect) * gem.Indexed(values, (i,)), (i,))

    result = cancel_indirect_deltas(expression)
    assert result.free_indices == (k,)
    actual, = evaluate([result])
    assert numpy.array_equal(actual.arr, values.array[entries])


def test_unflatten_factorises_local_sum():
    extent = 3
    p = gem.JaggedIndex(extent=extent)
    q = gem.JaggedIndex(extent=extent, parents=(p,))
    ip, iq = gem.indices(2)
    A = gem.Variable("A", (extent, 2))
    B = gem.Variable("B", (extent, extent, 2))
    C = gem.Variable("C", (extent, 2))
    D = gem.Variable("D", (extent, extent, 2))
    lattice = gem.Sum(
        gem.Product(gem.Indexed(A, (p, ip)), gem.Indexed(B, (p, q, iq))),
        gem.Product(gem.Indexed(C, (p, ip)), gem.Indexed(D, (p, q, iq))),
    )
    table = gem.FlattenedTensor(lattice, (p, q))

    r = gem.Index(extent=6)
    w = gem.Variable("w", (6,))
    expression = gem.IndexSum(
        gem.Product(gem.Indexed(table, (r,)), gem.Indexed(w, (r,))), (r,))
    result = contraction(expression)

    sums = [node for node in traversal((result,))
            if isinstance(node, gem.IndexSum)]
    assert sums
    assert all(len(node.multiindex) == 1 for node in sums)
    assert not any(isinstance(node, gem.FlattenedTensor)
                   for node in traversal((result,)))


def test_distribute_sum_preserves_rectangular_multiplicity():
    """Preserve rectangular contraction multiplicity after distribution."""
    indices = tuple(gem.Index(extent=2) for _ in range(2))
    extra = gem.Index(extent=2)

    def unit(index):
        return gem.Indexed(gem.Literal(numpy.ones(2)), (index,))

    factor = gem.Sum(gem.IndexSum(unit(indices[0]) * unit(extra), (extra,)),
                     unit(indices[1]))
    expression = gem.IndexSum(factor, indices)
    terms = distribute_sum(
        expression, predicate=lambda node: isinstance(node, gem.Sum))
    expression = gem.Sum(*terms)
    value, = evaluate([expression])
    assert value.arr == 12


def test_sum_factorise_jagged_distribution():
    """Preserve the joint jagged domain after distribution."""
    parent = gem.JaggedIndex(extent=3)
    child = gem.JaggedIndex(extent=3, parents=(parent,))

    def unit(index: gem.Index) -> gem.Node:
        """Return a unit vector carrying one free index.

        Parameters
        ----------
        index
            Free index of the vector.

        Returns
        -------
        gem.Node
            Indexed unit vector.
        """
        return gem.Indexed(gem.Literal(numpy.ones(3)), (index,))

    triangle = numpy.fromfunction(
        lambda i, j: j < 3 - i, (3, 3), dtype=int)
    factor = gem.Sum(
        unit(parent), gem.Indexed(gem.Literal(triangle), (parent, child)))
    expression = gem.IndexSum(factor, (parent, child))
    terms = distribute_sum(
        expression, predicate=lambda node: isinstance(node, gem.Sum))
    expression = gem.Sum(*terms)
    value, = evaluate([expression])
    assert value.arr == 12


def test_rename_index_under_variable_index():
    """Renaming a bound index must reach the lookup of an indirect gather."""
    values = gem.Literal(numpy.array([10.0, 20.0, 30.0]))
    lookup = gem.Literal(numpy.array([2, 0, 1], dtype=gem.uint_type),
                         dtype=gem.uint_type)

    k, kp = gem.indices(2)
    gather = gem.Indexed(
        values, (gem.VariableIndex(gem.Indexed(lookup, (k,))),))
    assert k in gather.free_indices

    # This is how make_renamer separates two sums that bind the same index.
    renamed = gem.Indexed(gem.ComponentTensor(gather, (k,)), (kp,))
    assert renamed.free_indices == (kp,)


def test_product_of_sums_over_one_index():
    """Two sums that bind the same index expand to a double sum, not one."""
    from gem.interpreter import evaluate
    from gem.optimise import make_rename_map, make_renamer

    values = gem.Literal(numpy.array([1.0, 2.0, 3.0]))
    lookup = gem.Literal(numpy.array([2, 0, 1], dtype=gem.uint_type),
                         dtype=gem.uint_type)
    k, = gem.indices(1)
    gather = gem.Indexed(
        values, (gem.VariableIndex(gem.Indexed(lookup, (k,))),))

    renamer = make_renamer(make_rename_map())
    (k0,), first = renamer((k,))
    (k1,), second = renamer((k,))
    assert k0 != k1

    square = gem.IndexSum(gem.Product(first(gather), second(gather)), (k0, k1))
    result, = evaluate([square])
    assert numpy.isclose(result.arr, (1.0 + 2.0 + 3.0) ** 2)


@pytest.mark.parametrize("extent", [2, 3, 4])
def test_unflatten_contraction_preserves_multiplicity(extent):
    p = gem.JaggedIndex(extent=extent)
    q = gem.JaggedIndex(extent=extent, parents=(p,))
    values = numpy.fromfunction(lambda i, j: i + j < extent, (extent, extent))
    table = gem.FlattenedTensor(gem.Indexed(gem.Literal(values), (p, q)), (p, q))
    i, k = gem.Index(extent=table.shape[0]), gem.Index(extent=2)
    vector = gem.Indexed(gem.Literal([2., 3.]), (k,))
    expression = gem.IndexSum(gem.Indexed(table, (i,)) + vector, (i, k))
    actual, = evaluate([contraction(expression)])
    assert actual.arr == 7 * table.shape[0]


def test_unflatten_preserves_external_jagged_parent():
    p = gem.JaggedIndex(extent=3)
    q = gem.JaggedIndex(extent=3, parents=(p,))
    triangle = gem.Literal(numpy.fromfunction(lambda i, j: i + j < 3, (3, 3)))
    table = gem.FlattenedTensor(gem.Indexed(triangle, (p, q)), (p, q))
    i, s = gem.Index(extent=6), gem.Index(extent=3)
    k = gem.JaggedIndex(extent=3, parents=(s,))
    b = gem.Indexed(triangle, (s, k))
    expression = gem.IndexSum(gem.Indexed(table, (i,)) * b + b, (i, k))
    actual, = evaluate([contraction(expression)])
    assert numpy.array_equal(actual.arr, [36., 24., 12.])


def test_distribute_sum_conditions_on_free_parent():
    s = gem.Index(extent=3)
    k = gem.JaggedIndex(extent=3, parents=(s,))
    triangle = gem.Literal(numpy.fromfunction(lambda i, j: i + j < 3, (3, 3)))
    b = gem.Indexed(triangle, (s, k))
    a = gem.Indexed(gem.Literal(numpy.ones(3)), (s,))
    expression = gem.IndexSum(a + b, (k,))
    distributed = gem.Sum(*distribute_sum(expression, lambda node: isinstance(node, gem.Sum)))
    actual, = evaluate([distributed])
    assert numpy.array_equal(actual.arr, [6., 4., 2.])


@pytest.mark.parametrize('kind', ['abs', 'mixed'])
def test_select_facet_expression(kind):
    """Facet selection preserves node parameters and differing structures."""
    from gem.interpreter import evaluate
    from gem.optimise import select_expression

    x = gem.Variable('x', ())
    facet = gem.Index(extent=2)
    expressions = [gem.MathFunction('abs', x),
                   gem.MathFunction('abs', gem.Product(gem.Literal(4.), x))]
    if kind == 'mixed':
        expressions[1] = gem.Product(gem.Literal(2.), x)
    selected = select_expression(expressions, facet)
    actual, = evaluate([selected], {x: numpy.asarray(9.)})
    expected = evaluate(expressions, {x: numpy.asarray(9.)})
    assert numpy.array_equal(actual.arr, [value.arr for value in expected])


def test_select_shared_expression_dag(monkeypatch):
    """Facet selection visits shared products without expanding the DAG."""
    from gem.optimise import select_expression

    expressions = [gem.Variable('a', ()), gem.Variable('b', ())]
    for _ in range(8):
        expressions = [e*e for e in expressions]
    reconstruct = gem.Product.reconstruct
    visits = []

    def counted(node, *children):
        visits.append(node)
        return reconstruct(node, *children)

    monkeypatch.setattr(gem.Product, 'reconstruct', counted)
    select_expression(expressions, gem.Index(extent=2))
    assert len(visits) <= 8


def test_select_expression_is_deterministic():
    """Selecting equal expressions twice gives equal results."""
    from gem.optimise import select_expression

    x = gem.Variable('x', (3,))
    i, j = gem.indices(2)
    expressions = [
        gem.ComponentTensor(gem.IndexSum(gem.Product(
            gem.Indexed(gem.Variable(name, (2, 3)), (i, j)),
            gem.Indexed(x, (j,))), (j,)), (i,))
        for name in 'AB']
    facet = gem.Index(extent=2)
    assert (select_expression(expressions, facet)
            == select_expression(expressions, facet))


def test_select_expression_avoids_capture():
    """A bound index of one expression may be free in another."""
    from gem.interpreter import evaluate
    from gem.optimise import select_expression

    x = gem.Variable('x', (2,))
    y = gem.Variable('y', (2,))
    i, j = gem.indices(2)
    expressions = [
        gem.ComponentTensor(gem.Product(gem.Indexed(x, (i,)),
                                        gem.Indexed(x, (i,))), (i,)),
        gem.ComponentTensor(gem.Product(
            gem.Indexed(x, (j,)),
            gem.MathFunction('abs', gem.Indexed(y, (i,)))), (j,))]
    facet = gem.Index(extent=2)
    selected = gem.ComponentTensor(
        gem.Indexed(select_expression(expressions, facet), (j,)), (facet, i, j))
    expected = gem.ComponentTensor(
        gem.Indexed(gem.ListTensor(expressions), (facet, j)), (facet, i, j))
    bindings = {x: numpy.asarray([2., 3.]),
                y: numpy.asarray([-5., 7.])}
    actual, expected = evaluate([selected, expected], bindings)
    assert numpy.array_equal(actual.arr, expected.arr)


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


def test_unit_vectors_preserve_jagged_bounds():
    i = gem.Index(extent=3)
    j = gem.JaggedIndex(extent=3, parents=(i,))
    unit = gem.Literal([0., 0., 1.])
    factors = [unit[i], unit[j]]
    assert gem.optimise.replace_unit_vectors((i, j), factors) == factors
