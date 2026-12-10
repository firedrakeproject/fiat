import numpy
import pytest

import gem
from gem.interpreter import evaluate
from gem.optimise import contraction as optimise_contraction, sum_factorise


def contraction(nfactors, ndims, extent=2):
    """Build a product of independent contractions.

    Each factor contracts a table with a coefficient over its own indices,
    as a tensor product coefficient evaluation does, so no factor carries
    the indices of another.
    """
    numpy.random.seed(0)
    sum_indices = []
    factors = []
    expected = 1.0
    for _ in range(nfactors):
        indices = tuple(gem.Index(extent=extent) for _ in range(ndims))
        table = numpy.random.rand(*(extent,) * ndims)
        coefficient = numpy.random.rand(*(extent,) * ndims)
        factors.append(gem.Indexed(gem.Literal(table), indices))
        factors.append(gem.Indexed(gem.Literal(coefficient), indices))
        sum_indices.extend(indices)
        expected *= numpy.sum(table * coefficient)
    return tuple(sum_indices), factors, expected


@pytest.mark.parametrize("nfactors,ndims", [(1, 3), (2, 3), (3, 3), (5, 3), (3, 5)])
def test_independent_contractions(nfactors, ndims):
    # Contractions that share no factor are independent, so they are
    # factorised separately rather than by searching the orderings that
    # interleave them.  Together they exceed what one exhaustive search
    # can handle.
    sum_indices, factors, expected = contraction(nfactors, ndims)
    assert len(sum_indices) == nfactors * ndims

    expression = sum_factorise(sum_indices, factors)
    assert expression.free_indices == ()

    result, = evaluate([expression])
    assert numpy.allclose(result.arr, expected)


def test_greedy_contraction():
    # A single connected contraction too large to search exhaustively is
    # ordered greedily, cheapest contraction first.
    numpy.random.seed(0)
    extent = 2
    indices = tuple(gem.Index(extent=extent) for _ in range(7))
    table = numpy.random.rand(*(extent,) * len(indices))
    coefficient = numpy.random.rand(*(extent,) * len(indices))
    factors = [gem.Indexed(gem.Literal(table), indices),
               gem.Indexed(gem.Literal(coefficient), indices)]

    expression = sum_factorise(indices, factors)
    assert expression.free_indices == ()

    result, = evaluate([expression])
    assert numpy.allclose(result.arr, numpy.sum(table * coefficient))


def test_list_tensor_broadcast_reduction():
    """A ListTensor entry that does not depend on a summed index is
    multiplied by the extent of the index."""
    i = gem.Index(extent=2)
    j = gem.Index(extent=2)
    k = gem.Index(extent=3)
    a = gem.Literal([2, 3])
    b = gem.Literal([7, 11, 13])
    table = gem.ListTensor([a[j], b[k]])
    expression = gem.IndexSum(table[i], (j, k))

    expected, actual = evaluate([expression, optimise_contraction(expression)])
    assert actual.fids == expected.fids
    numpy.testing.assert_array_equal(actual.arr, expected.arr)


def test_delta_substitution_under_sum():
    """Delta cancellation must rename a sum index that the substitution
    would otherwise capture."""
    i, j = gem.indices(2)
    table = gem.Literal([[1, 2], [8, 16]])
    a = gem.Literal([2, 3])
    expression = gem.IndexSum(gem.Delta(i, j) * (gem.IndexSum(table[i, j], (j,)) + a[i]), (i,))

    expected, actual = evaluate([expression, optimise_contraction(expression)])
    assert actual.fids == expected.fids
    numpy.testing.assert_array_equal(actual.arr, expected.arr)


def test_delta_trace():
    """A sum over both indices of a Delta gives the extent of the indices."""
    i, j = (gem.Index(extent=2) for _ in range(2))
    expression = gem.IndexSum(gem.Delta(i, j), (i, j))

    expected, actual = evaluate([expression, optimise_contraction(expression)])
    numpy.testing.assert_array_equal(actual.arr, expected.arr)
