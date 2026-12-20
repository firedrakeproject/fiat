"""Symbolic differentiation of GEM expressions."""

from gem.gem import (Constant, Division, ListTensor, Node, Power, Product, Sum,
                     Variable, Zero, one)
from gem.node import Memoizer


def differentiate(expression: Node, variable: Variable) -> Node:
    """Differentiate a GEM expression with respect to a scalar variable.

    Parameters
    ----------
    expression : gem.Node
        A scalar expression or a list tensor of scalar expressions. Supported
        operations are addition, multiplication, division and constant powers.
    variable : gem.Variable
        Scalar variable. Hold all other variables fixed.

    Returns
    -------
    gem.Node
        Partial derivative with the same shape as the expression.

    Raises
    ------
    ValueError
        If the differentiation variable is not a scalar variable.
    NotImplementedError
        If the expression contains an unsupported operation.
    """
    if not isinstance(variable, Variable) or variable.shape:
        raise ValueError("Differentiation requires a scalar GEM variable")

    def derivative(node: Node, rec: Memoizer) -> Node:
        """Apply the chain rule to one node."""
        if isinstance(node, (Constant, Variable)):
            return one if node == variable else Zero(node.shape)
        if isinstance(node, (ListTensor, Sum)):
            return node.reconstruct(*map(rec, node.children))
        if isinstance(node, Product):
            a, b = node.children
            return rec(a) * b + a * rec(b)
        if isinstance(node, Division):
            a, b = node.children
            return (rec(a) - node * rec(b)) / b
        if isinstance(node, Power):
            a, b = node.children
            if not isinstance(b, Constant):
                raise NotImplementedError("Differentiation requires a constant exponent")
            if b.value == 0:
                return Zero()
            if b.value == 1:
                return rec(a)
            return b * a**(b.value - 1) * rec(a)
        raise NotImplementedError(f"Cannot differentiate GEM node {type(node).__name__}")

    return Memoizer(derivative)(expression)
