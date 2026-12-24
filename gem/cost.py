"""Cost models for GEM expressions.

:func:`node_cost` gives the cost of one operation. The scheduler counts
how often the enclosing loops execute it. Before scheduling,
:func:`estimate_cost` counts one execution for each combination of
the free indices.
"""

import math
from functools import singledispatch

from gem.gem import (Comparison, ComponentTensor, Division, IndexSum, Inverse, Literal,
                     MathFunction, MaxValue, MinValue, Power, Product,
                     Solve, Sum)
from gem.jagged import index_components, jagged_lattice, simplex_size
from gem.node import traversal


@singledispatch
def node_cost(node):
    """Estimate the cost of one evaluation of a GEM node.

    The caller counts the child nodes separately and multiplies each
    cost by the number of evaluations.

    :arg node: a GEM expression node
    :returns: operations performed at the node itself
    """
    return 0


@node_cost.register(Product)
def _(node):
    # The operation that uses a negated value can absorb the sign.
    if any(isinstance(child, Literal) and not child.shape and child.value == -1
           for child in node.children):
        return 0
    return 1


@node_cost.register(Sum)
@node_cost.register(Division)
@node_cost.register(Comparison)
@node_cost.register(MathFunction)
@node_cost.register(MinValue)
@node_cost.register(MaxValue)
def _(node):
    return 1


@node_cost.register(Power)
def _(node):
    _, exponent = node.children
    if isinstance(exponent, Literal) and not exponent.shape:
        value = exponent.value
        if value > 0 and value == math.floor(value):
            # Repeated squaring.
            return int(math.ceil(math.log2(value)))
    return 5  # heuristic


@node_cost.register(Inverse)
def _(node):
    n, _ = node.shape
    return 2 * n ** 3


@node_cost.register(Solve)
def _(node):
    n, m = node.shape
    # The estimate includes the inverse and its application to m right-hand sides.
    return 2 * n * m + 2 * n ** 3


def iteration_count(indices):
    """Count the points of a rectangular iteration space.

    :arg indices: indices an operation depends on
    :returns: the number of executions of the operation
    """
    return math.prod(index.extent for index in indices)


def domain_size(indices):
    """Count the points in the iteration domain.

    A jagged index uses its reduced bound when all its parents occur
    in ``indices``. Otherwise it uses its full extent.

    :arg indices: indices an operation depends on
    :returns: the number of executions of the operation
    """
    indices = tuple(dict.fromkeys(indices))
    if not any(index.parents for index in indices):
        return iteration_count(indices)
    total = 1
    for group in index_components(indices):
        size = simplex_size(group)
        total *= len(jagged_lattice(group)) if size is None else size
    return total


def index_space_literal(indices):
    """Return the number of index tuples as a scalar literal.

    Summing the empty product over the indices counts each tuple once.

    :arg indices: indices spanning the space
    :returns: the number of points as a floating-point literal
    """
    return Literal(float(domain_size(indices)))


def operation_count(node):
    """Estimate the scalar operations performed by one GEM node.

    :arg node: scalar expression node
    :returns: operations over the node's complete iteration domain
    """
    if isinstance(node, IndexSum):
        # One accumulation per point of the body's domain.
        body, = node.children
        return domain_size(body.free_indices)
    if isinstance(node, (Inverse, Solve)):
        # The tensor shape already accounts for the work on each entry.
        return node_cost(node)
    return node_cost(node) * domain_size(node.free_indices)


def has_arithmetic(expressions):
    """Check whether any expression requires scalar arithmetic.

    Sharing a table lookup alone would add storage without saving arithmetic.

    :arg expressions: roots of a scalar GEM expression DAG
    :returns: whether any node requires arithmetic
    """
    return any(map(operation_count, traversal(tuple(expressions))))


def estimate_cost(expressions):
    """Estimate arithmetic work and contraction storage for a GEM DAG.

    Count each shared operation once per combination of its free indices.
    Each term of an :class:`~gem.gem.IndexSum` contributes one addition.
    The sizes of intermediate sums and tensors estimate storage before
    the scheduler assigns temporaries.

    :arg expressions: roots of a scalar GEM expression DAG
    :returns: the operation count, total storage, largest temporary and
              number of nodes, in order of priority
    """
    nodes = tuple(traversal(tuple(expressions)))
    sizes = [domain_size(node.free_indices) for node in nodes if isinstance(node, IndexSum)]
    sizes.extend(domain_size(node.free_indices) * domain_size(node.multiindex)
                 for node in nodes if isinstance(node, ComponentTensor))
    return (sum(map(operation_count, nodes)),
            sum(sizes),
            max(sizes, default=0),
            len(nodes))
