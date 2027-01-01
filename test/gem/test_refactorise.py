from functools import partial

import numpy
import pytest

import gem
from gem.interpreter import evaluate
from gem.node import traversal
from gem.refactorise import ATOMIC, COMPOUND, OTHER, FactorisationError, Monomial, collect_monomials


def classify(atomics_set, expression):
    if expression in atomics_set:
        return ATOMIC

    for node in traversal([expression]):
        if node in atomics_set:
            return COMPOUND

    return OTHER


def classify_tables(tables, expression):
    """Classify the entries of each tensor in ``tables`` as atomic, however they are indexed."""
    if isinstance(expression, gem.Indexed) and expression.children[0] in tables:
        return ATOMIC

    for node in traversal([expression]):
        if isinstance(node, gem.Indexed) and node.children[0] in tables:
            return COMPOUND

    return OTHER


def evaluate_monomials(expression, tables):
    """Evaluate ``expression`` and the sum of its monomials."""
    monomials, = collect_monomials([expression], partial(classify_tables, tables))
    result = gem.Sum(*(gem.IndexSum(gem.Product(*m.atomics, m.rest), m.sum_indices)
                       for m in monomials))
    return evaluate([expression, result])


def classify_arguments(argument_indices, expression):
    """Classify as argument factorisation in spectral mode does."""
    n = len(argument_indices.intersection(expression.free_indices))
    if n == 0:
        return OTHER
    if n == 1 and isinstance(expression, (gem.Delta, gem.Indexed)):
        if not any(isinstance(node, gem.Delta) for node in traversal(expression.children)):
            return ATOMIC
    return COMPOUND


def free_selection(a, i, j):
    """Select entries with different component selectors by a free index."""
    w = gem.Literal([2, 3])
    return gem.ListTensor([gem.Delta(a, 0) * w[0], gem.Delta(a, 1) * w[1]])[i]


def bound_selection(a, i, j):
    """Select entries with different component selectors by a summed index."""
    w = gem.Literal([2, 3])
    table = gem.ListTensor([gem.Delta(a, 0) * w[0], gem.Delta(a, 1) * w[1]])
    return gem.IndexSum(table[j] * w[j], (j,))


def shared_selection(a, i, j):
    """Select entries that share a tabulation but not a component selector."""
    q = gem.Index(extent=2)
    phi = gem.Literal([[5, 7], [11, 13]])[a, q]
    w = gem.Literal([2, 3])
    table = gem.ListTensor([gem.Delta(i, 0) * phi, 2 * phi])
    return gem.IndexSum(table[j] * w[q], (q,))


def nested_selection(a, i, j):
    """Select an entry that selects another entry."""
    w = gem.Literal([2, 3])
    inner = gem.ListTensor([gem.Delta(a, 0) * w[0], gem.Delta(a, 1) * w[1]])
    return gem.ListTensor([inner[j], gem.Delta(a, 0) * w[j]])[i]


@pytest.mark.parametrize("make_expression", [free_selection, bound_selection,
                                             shared_selection, nested_selection])
def test_refactorise_list_tensor_selection(make_expression):
    """An indexed ListTensor whose entries depend on the arguments in
    different ways can be factorised as a sum over its entries."""
    a, i, j = (gem.Index(extent=2) for _ in range(3))
    expression = make_expression(a, i, j)

    classifier = partial(classify_arguments, {a, i})
    monomials, = collect_monomials([expression], classifier)
    result = gem.Sum(*(gem.IndexSum(gem.Product(*m.atomics, m.rest), m.sum_indices)
                       for m in monomials))
    expected, actual = evaluate([expression, result])
    assert set(actual.fids) == set(expected.fids)
    numpy.testing.assert_array_equal(actual.broadcast(expected.fids), expected.arr)


def test_refactorise_product_keeps_free_index():
    """Expanding a product must not bind a free index of one factor by a
    sum over the same index in another factor."""
    j = gem.Index(extent=2)
    b = gem.Literal([2, 3])
    c = gem.Literal([5, 7])
    d = gem.Literal([11, 13])
    e = gem.Literal([17, 19])
    expression = (b[j] + c[j]) * (gem.IndexSum(d[j] * e[j], (j,)) + 1)

    expected, actual = evaluate_monomials(expression, {b, e})
    assert actual.fids == expected.fids
    numpy.testing.assert_array_equal(actual.arr, expected.arr)


@pytest.mark.parametrize("make_factor", [
    pytest.param(lambda reduction: reduction, id="reduction"),
    pytest.param(lambda reduction: reduction + 1, id="sum"),
])
def test_refactorise_free_sum_index(make_factor):
    """A sum over an index that is also free in the expression must not
    bind the free index."""
    i, = gem.indices(1)
    x = gem.Literal([2, 3])
    y = gem.Literal([7, 11])
    expression = x[i] * make_factor(gem.IndexSum(y[i], (i,)))

    expected, actual = evaluate_monomials(expression, {y})
    assert actual.fids == expected.fids
    numpy.testing.assert_array_equal(actual.arr, expected.arr)


def test_refactorise_delta_trace():
    """A sum over both indices of a Delta gives the extent of the indices."""
    i, j = (gem.Index(extent=2) for _ in range(2))
    k, = gem.indices(1)
    a = gem.Literal([2, 3])
    expression = gem.IndexSum(a[k] * gem.Delta(i, j), (i, j))

    expected, actual = evaluate_monomials(expression, {a})
    assert actual.fids == expected.fids
    numpy.testing.assert_array_equal(actual.arr, expected.arr)


def test_refactorise_sqrt() -> None:
    u = gem.Variable('u', ())
    expr = gem.sqrt(u)

    monomials, = collect_monomials([expr], partial(classify, set()))
    assert list(monomials) == [Monomial((), (), expr)]

    with pytest.raises(FactorisationError) as error:
        collect_monomials([expr], partial(classify, {u}))
    assert error.value.args == (expr,)


def test_refactorise_rebound_sum_index():
    """A contraction buried in the non-atomic factors may bind an index that
    the monomial itself already sums over."""
    f = gem.Variable('f', (3,))
    u = gem.Variable('u', (3,))
    v = gem.Variable('v', ())

    i = gem.Index()
    f_i = gem.Indexed(f, (i,))
    u_i = gem.Indexed(u, (i,))
    classifier = partial(classify, {u_i, v})

    # \sum_i u_i*(v + \sum_i f_i)
    expr = gem.IndexSum(
        gem.Product(u_i, gem.Sum(v, gem.IndexSum(f_i, (i,)))),
        (i,)
    )

    monomials = list(collect_monomials([expr], classifier)[0])
    assert [m.atomics for m in monomials] == [(u_i, v), (u_i,)]
    for m in monomials:
        assert m.sum_indices == (i,)
        # The rebound index stays bound inside its own contraction.
        assert i not in m.rest.free_indices


@pytest.mark.parametrize("carried", [False, True],
                         ids=["nothing-carries-i", "another-factor-carries-i"])
def test_refactorise_zero_rest(carried):
    """A Zero among the non-atomic factors absorbs the product, and with it
    the free indices of the factors it multiplies."""
    g = gem.Variable('g', (3,))
    u = gem.Variable('u', (3,))
    w = gem.Variable('w', ())

    i = gem.Index(extent=3)
    g_i = gem.Indexed(g, (i,))
    u_i = gem.Indexed(u, (i,))
    classifier = partial(classify, {u_i})

    # \sum_i [g_i*](w > 0 ? u_i : 0), whose second monomial contracts i over
    # a rest that the empty branch has zeroed.
    condition = gem.Comparison('>', w, gem.Literal(0))
    body = gem.Conditional(condition, u_i, gem.Zero())
    if carried:
        body = gem.Product(g_i, body)
    expr = gem.IndexSum(body, (i,))

    monomials = list(collect_monomials([expr], classifier)[0])
    assert [m.atomics for m in monomials] == [(u_i,), ()]
    assert monomials[1].rest == gem.Zero()


def test_refactorise_keeps_argument_delta():
    p = gem.Index(extent=2)
    q = gem.Index(extent=2)
    r = gem.Index(extent=2)
    c = gem.Variable("c", (2,))
    expr = gem.IndexSum(gem.Delta(q, r) * gem.Delta(q, p) * (1 / c[q]), (q,))

    classifier = partial(classify_arguments, {r})
    monomials, = collect_monomials([expr], classifier)
    monomial, = monomials
    assert monomial == Monomial((), (gem.Delta(p, r),), 1 / c[p])


def test_refactorise_cancels_deltas():
    """A Delta cancels an index contracted by a monomial, collapsing the sum.

    The dual basis of a point evaluation element is a Delta between the node
    and the point, so a contraction against it has to collapse rather than be
    carried out.  Expansion reaches a Delta among a monomial's factors and one
    nested in a product of rests, but not one left under a Sum.
    """
    A = gem.Variable('A', (4, 3))
    B = gem.Variable('B', (3,))
    C = gem.Variable('C', (3,))

    j = gem.Index(extent=4)
    p = gem.Index(extent=3)
    q = gem.Index(extent=3)
    delta = gem.Delta(p, q)
    A_qj, A_pj = gem.Indexed(A, (j, q)), gem.Indexed(A, (j, p))
    B_q, B_p = gem.Indexed(B, (q,)), gem.Indexed(B, (p,))
    C_q, C_p = gem.Indexed(C, (q,)), gem.Indexed(C, (p,))
    classifier = partial(classify, {A_qj})

    # \sum_q (delta_pq*A_qj + delta_pq*B_q)*(A_qj + C_q)
    expr = gem.IndexSum(
        gem.Product(gem.Sum(gem.Product(delta, A_qj), gem.Product(delta, B_q)),
                    gem.Sum(A_qj, C_q)),
        (q,)
    )

    factored, under_sum, nested = collect_monomials([expr], classifier)[0]

    assert factored == Monomial((), (A_pj, A_pj), gem.Literal(1.))
    assert nested == Monomial((), (), gem.Product(C_p, B_p))
    assert under_sum.sum_indices == (q,)


def test_distributed_contraction_counts_constant_summands():
    """A constant summand contributes once per value of the summation index."""
    import numpy
    from gem.interpreter import evaluate

    i, j, k = gem.indices(3)
    a = gem.Literal(numpy.ones((2, 3)))[i, k]
    b = gem.Literal(numpy.full(2, 2.))[i]
    c = gem.Literal(numpy.ones(2))[j]
    expression = gem.IndexSum((a + b) * c, (k,))
    monomials, = collect_monomials([expression], partial(classify, {a, b, c}))
    result = gem.Sum(*(gem.IndexSum(gem.Product(*atomics, rest), sum_indices)
                       for sum_indices, atomics, rest in monomials))
    actual, expected = evaluate([gem.ComponentTensor(e, (i, j))
                                for e in (result, expression)])
    assert numpy.array_equal(actual.arr, expected.arr)
