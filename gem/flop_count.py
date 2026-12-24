"""
This file contains all the necessary functions to accurately count the
total number of floating point operations for a given script.
"""

from functools import singledispatch

import numpy

import gem.gem as gem
from gem.cost import node_cost


@singledispatch
def flops(expr):
    raise NotImplementedError(f"Don't know how to count flops of {type(expr)}")


@flops.register(gem.Failure)
def flops_failure(expr):
    raise TypeError("Not expecting a Failure node")


@flops.register(gem.Tensor)
@flops.register(gem.Identity)
@flops.register(gem.Delta)
@flops.register(gem.Zero)
@flops.register(gem.Literal)
@flops.register(gem.Index)
@flops.register(gem.VariableIndex)
def flops_zero(expr):
    # Initial set up of these Gem nodes are of 0 floating point operations.
    return 0


@flops.register(gem.LogicalNot)
@flops.register(gem.LogicalAnd)
@flops.register(gem.LogicalOr)
@flops.register(gem.ListTensor)
@flops.register(gem.FloorDiv)
@flops.register(gem.Remainder)
def flops_zeroplus(expr):
    # These nodes contribute 0 floating point operations, but their children may not.
    # FloorDiv and Remainder are integer arithmetic on indices.
    return 0 + sum(expression_flops(child)
                   for child in expr.children)


@flops.register(gem.Product)
@flops.register(gem.Sum)
@flops.register(gem.Division)
@flops.register(gem.Comparison)
@flops.register(gem.MathFunction)
@flops.register(gem.MinValue)
@flops.register(gem.MaxValue)
@flops.register(gem.Power)
def flops_arithmetic(expr):
    # The scheduler counts loop iterations. The cost model in gem.cost
    # counts combinations of free indices before the loops are known.
    return node_cost(expr) + sum(expression_flops(child)
                                 for child in expr.children)


@flops.register(gem.Conditional)
def flops_conditional(expr):
    condition, then, else_ = (expression_flops(child)
                              for child in expr.children)
    return condition + max(then, else_)


@flops.register(gem.Indexed)
@flops.register(gem.FlexiblyIndexed)
def flops_indexed(expr):
    aggregate = sum(expression_flops(child)
                    for child in expr.children)
    # Average flops per entry
    return aggregate / numpy.prod(expr.children[0].shape, dtype=int)


@flops.register(gem.IndexSum)
def flops_indexsum(expr):
    raise TypeError("Not expecting IndexSum")


@flops.register(gem.Inverse)
@flops.register(gem.Solve)
def flops_dense_linear_algebra(expr):
    return node_cost(expr) + sum(expression_flops(child)
                                 for child in expr.children)


@flops.register(gem.ComponentTensor)
def flops_componenttensor(expr):
    child, = expr.children
    return numpy.prod(expr.shape, dtype=int) * expression_flops(child)


def expression_flops(expression: gem.Node) -> int:
    """Return the approximate number of FLOPs required for an expression.

    Parameters
    ----------
    expression : gem.gem.Node
        The GEM expression.

    Returns
    -------
    int
        FLOP count for the expression
    """
    return flops(expression)
