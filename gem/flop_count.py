"""
This file contains all the necessary functions to accurately count the
total number of floating point operations for a given script.
"""

from functools import singledispatch
import math

import numpy

import gem.gem as gem


@singledispatch
def flops(expr):
    raise NotImplementedError(f"Don't know how to count flops of {type(expr)}")


@flops.register
def _(ii: gem.MultiIndex, /) -> int:
    # Index expressions do no FLOPs
    return 0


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
def flops_product(expr):
    # Multiplication by -1 is not a flop.
    a, b = expr.children
    if isinstance(a, gem.Literal) and a.value == -1:
        return expression_flops(b)
    elif isinstance(b, gem.Literal) and b.value == -1:
        return expression_flops(a)
    else:
        return 1 + sum(expression_flops(child)
                       for child in expr.children)


@flops.register(gem.Sum)
@flops.register(gem.Division)
@flops.register(gem.Comparison)
@flops.register(gem.MathFunction)
@flops.register(gem.MinValue)
@flops.register(gem.MaxValue)
def flops_oneplus(expr):
    return 1 + sum(expression_flops(child)
                   for child in expr.children)


@flops.register(gem.Power)
def flops_power(expr):
    base, exponent = expr.children
    base_flops = expression_flops(base)
    if isinstance(exponent, gem.Literal):
        exponent = exponent.value
        if exponent > 0 and exponent == math.floor(exponent):
            return base_flops + int(math.ceil(math.log2(exponent)))
        else:
            return base_flops + 5  # heuristic
    else:
        return base_flops + 5   # heuristic


@flops.register(gem.Conditional)
def flops_conditional(expr):
    condition, then, else_ = (expression_flops(child)
                              for child in expr.children)
    return condition + max(then, else_)


@flops.register
def _(indexed: gem.Indexed, /) -> int:
    # Average flops per entry
    agg = indexed.aggregate
    return expression_flops(agg) / numpy.prod(agg.shape, dtype=int)


@flops.register(gem.IndexSum)
def flops_indexsum(expr):
    raise TypeError("Not expecting IndexSum")


@flops.register(gem.Inverse)
def flops_inverse(expr):
    n, _ = expr.shape
    # 2n^3 + child flop count
    return 2*n**3 + sum(expression_flops(child)
                        for child in expr.children)


@flops.register(gem.Solve)
def flops_solve(expr):
    n, m = expr.shape
    # 2mn + inversion cost of A + children flop count
    return 2*n*m + 2*n**3 + sum(expression_flops(child)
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
