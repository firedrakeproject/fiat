"""Symbolic differentiation of GEM expressions."""

from functools import singledispatch

from gem.gem import (Constant, Division, ListTensor, Node, Power, Product, Sum,
                     Variable, Zero, one)
from gem.node import Memoizer


@singledispatch
def _differentiate(node: Node, rec: Memoizer) -> Node:
    """Apply the chain rule to a GEM node."""
    raise NotImplementedError(f"Cannot differentiate GEM node {type(node).__name__}")


@_differentiate.register(Constant)
@_differentiate.register(Variable)
def _differentiate_terminal(node: Constant | Variable, rec: Memoizer) -> Node:
    """Hold all variables except the differentiation variable fixed."""
    return one if node == rec.variable else Zero(node.shape)


@_differentiate.register(Sum)
@_differentiate.register(ListTensor)
def _differentiate_linear(node: Sum | ListTensor, rec: Memoizer) -> Node:
    """Differentiate each operand of a linear operation."""
    return node.reconstruct(*map(rec, node.children))


@_differentiate.register(Product)
def _differentiate_product(node: Product, rec: Memoizer) -> Node:
    """Apply the product rule."""
    a, b = node.children
    return rec(a) * b + a * rec(b)


@_differentiate.register(Division)
def _differentiate_division(node: Division, rec: Memoizer) -> Node:
    """Reuse the quotient in its derivative."""
    a, b = node.children
    return (rec(a) - node * rec(b)) / b


@_differentiate.register(Power)
def _differentiate_power(node: Power, rec: Memoizer) -> Node:
    """Differentiate a power with a constant exponent."""
    a, b = node.children
    if not isinstance(b, Constant):
        raise NotImplementedError("Differentiation requires a constant exponent")
    if b.value == 0:
        return Zero()
    if b.value == 1:
        return rec(a)
    return b * a**(b.value - 1) * rec(a)


def differentiate(variable: Variable) -> Memoizer:
    """Return the partial derivative operator for a scalar GEM variable.

    Parameters
    ----------
    variable : gem.Variable
        Scalar variable. Hold all other variables fixed.

    Returns
    -------
    gem.node.Memoizer
        A callable that differentiates arithmetic expressions and list
        tensors. Reuse it to share derivatives of common subexpressions.
    """
    if not isinstance(variable, Variable) or variable.shape:
        raise ValueError("Differentiation requires a scalar GEM variable")
    mapper = Memoizer(_differentiate)
    mapper.variable = variable
    return mapper


def diff(f: Node, x: Variable) -> Node:
    """Differentiate a GEM expression with respect to a scalar variable.

    Parameters
    ----------
    f : gem.Node
        Arithmetic expression or list tensor of arithmetic expressions.
    x : gem.Variable
        Scalar variable. Hold all other variables fixed.

    Returns
    -------
    gem.Node
        Partial derivative of ``f`` with the same shape as ``f``.
    """
    return differentiate(x)(f)
