"""Estimate the floating-point operations in GEM expressions."""

from collections.abc import Callable, Set
from functools import singledispatch

import numpy

import gem.gem as gem
from gem.cost import iteration_count, node_cost


_ActiveIndices = frozenset[gem.Index]
_Count = Callable[[gem.Node, _ActiveIndices], int | float]


@singledispatch
def _flops(expr: gem.Node, count: _Count, active_indices: _ActiveIndices) -> int | float:
    raise NotImplementedError(f"Don't know how to count flops of {type(expr)}")


@_flops.register(gem.Failure)
def _flops_failure(expr: gem.Failure, count: _Count, active_indices: _ActiveIndices) -> int:
    raise ValueError("Not expecting a Failure node")


@_flops.register(gem.Variable)
@_flops.register(gem.Identity)
@_flops.register(gem.Delta)
@_flops.register(gem.Zero)
@_flops.register(gem.Literal)
@_flops.register(gem.Index)
@_flops.register(gem.VariableIndex)
def _flops_zero(expr: gem.Node | gem.IndexBase, count: _Count, active_indices: _ActiveIndices) -> int:
    return 0


@_flops.register(gem.LogicalNot)
@_flops.register(gem.LogicalAnd)
@_flops.register(gem.LogicalOr)
@_flops.register(gem.ListTensor)
@_flops.register(gem.FloorDiv)
@_flops.register(gem.Remainder)
def _flops_zeroplus(expr: gem.Node, count: _Count, active_indices: _ActiveIndices) -> int | float:
    # Count only the work in the operands, since these nodes perform
    # logical operations, tensor construction, or integer index arithmetic.
    return sum(count(child, active_indices) for child in expr.children)


@_flops.register(gem.Product)
@_flops.register(gem.Sum)
@_flops.register(gem.Division)
@_flops.register(gem.Comparison)
@_flops.register(gem.MathFunction)
@_flops.register(gem.MinValue)
@_flops.register(gem.MaxValue)
@_flops.register(gem.Power)
@_flops.register(gem.Inverse)
@_flops.register(gem.Solve)
def _flops_arithmetic(expr: gem.Node, count: _Count, active_indices: _ActiveIndices) -> int | float:
    return node_cost(expr) + sum(count(child, active_indices) for child in expr.children)


@_flops.register(gem.Conditional)
def _flops_conditional(expr: gem.Conditional, count: _Count, active_indices: _ActiveIndices) -> int | float:
    condition, then, else_ = (count(child, active_indices) for child in expr.children)
    return condition + max(then, else_)


@_flops.register(gem.Indexed)
@_flops.register(gem.FlexiblyIndexed)
def _flops_indexed(
    expr: gem.Indexed | gem.FlexiblyIndexed, count: _Count, active_indices: _ActiveIndices
) -> int | float:
    aggregate, = expr.children
    if isinstance(aggregate, gem.ComponentTensor):
        # The access supplies all the tensor indices and reads one entry.
        return count(aggregate, active_indices.union(aggregate.multiindex))
    return count(aggregate, active_indices) / numpy.prod(aggregate.shape, dtype=int)


@_flops.register(gem.IndexSum)
def _flops_indexsum(expr: gem.IndexSum, count: _Count, active_indices: _ActiveIndices) -> int:
    raise ValueError("Not expecting IndexSum")


@_flops.register(gem.ComponentTensor)
def _flops_componenttensor(expr: gem.ComponentTensor, count: _Count, active_indices: _ActiveIndices) -> int | float:
    child, = expr.children
    implicit = (index for index in expr.multiindex if index not in active_indices)
    return iteration_count(implicit) * count(child, active_indices.union(expr.multiindex))


def expression_flops(
    expression: gem.Node, temporaries: Set[gem.Node], top: bool = False,
    *, active_indices: _ActiveIndices = frozenset()
) -> int | float:
    """Estimate the operations required to evaluate a GEM expression.

    Parameters
    ----------
    expression
        The expression to evaluate.
    temporaries
        Expressions stored in temporaries.
    top
        Whether to evaluate the root expression even if it has a temporary.
    active_indices
        Indices fixed by enclosing loops. Charge implicit tensor axes at their
        rectangular extents.

    Returns
    -------
    int | float
        The estimated operation count.
    """
    def count(expr: gem.Node, indices: _ActiveIndices) -> int | float:
        if expr in temporaries:
            return 0
        return _flops(expr, count, indices)

    if top:
        return _flops(expression, count, active_indices)
    return count(expression, active_indices)
