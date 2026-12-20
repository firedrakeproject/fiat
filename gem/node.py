"""Generic abstract node class and utility functions for creating
expression DAG languages."""

import collections
from collections.abc import Callable, Mapping
import gem
from itertools import repeat


class Node(object):
    """Abstract node class.

    Nodes are not meant to be modified.

    A node can reference other nodes; they are called children. A node
    might contain data, or reference other objects which are not
    themselves nodes; they are not called children.

    Both the children (if any) and non-child data (if any) are
    required to create a node, or determine the equality of two
    nodes. For reconstruction, however, only the new children are
    necessary.
    """

    __slots__ = ('hash_value',)

    # Non-child data as the first arguments of the constructor.
    # To be (potentially) overridden by derived node classes.
    __front__ = ()

    # Non-child data as the last arguments of the constructor.
    # To be (potentially) overridden by derived node classes.
    __back__ = ()

    def _cons_args(self, children):
        """Constructs an argument list for the constructor with
        non-child data from 'self' and children from 'children'.

        Internally used utility function.
        """
        front_args = (getattr(self, name) for name in self.__front__)
        back_args = (getattr(self, name) for name in self.__back__)

        return (*front_args, *children, *back_args)

    @property
    def _arguments(self):
        return self._cons_args(self.children)

    def __reduce__(self):
        # Gold version:
        return type(self), self._arguments

    def reconstruct(self, *args):
        """Reconstructs the node with new children from
        'args'. Non-child data are copied from 'self'.

        Returns a new object.
        """
        return type(self)(*self._cons_args(args))

    def __repr__(self):
        repr_args = ', '.join(map(repr, self._arguments))
        return f"{type(self).__name__}({repr_args})"

    def __eq__(self, other):
        """Provides equality testing with quick positive and negative
        paths based on :func:`id` and :meth:`__hash__`.
        """
        if self is other:
            return True
        elif hash(self) != hash(other):
            return False
        else:
            return self.is_equal(other)

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        """Provides caching for hash values."""
        try:
            return self.hash_value
        except AttributeError:
            self.hash_value = self.get_hash()
            return self.hash_value

    def is_equal(self, other):
        """Equality predicate.

        This is the method to potentially override in derived classes,
        not :meth:`__eq__` or :meth:`__ne__`.
        """
        if type(self) is not type(other):
            return False
        return self._arguments == other._arguments

    def get_hash(self):
        """Hash function.

        This is the method to potentially override in derived classes,
        not :meth:`__hash__`.
        """
        return hash((type(self), *self._arguments))


def _make_traversal_children(node):
    if isinstance(node, (gem.Indexed, gem.FlexiblyIndexed)):
        # Include child nodes hidden in index expressions.
        return node.children + node.indirect_children
    else:
        return node.children


def pre_traversal(expression_dags):
    """Pre-order traversal of the nodes of expression DAGs.

    Notes
    -----
    This function also walks through nodes in index expressions
    (e.g., `VariableIndex`s); see ``_make_traversal_children()``.

    """
    seen = set()
    lifo = []
    # Some roots might be same, but they must be visited only once.
    # Keep the original ordering of roots, for deterministic code
    # generation.
    for root in expression_dags:
        if root not in seen:
            seen.add(root)
            lifo.append(root)

    while lifo:
        node = lifo.pop()
        yield node
        children = _make_traversal_children(node)
        for child in reversed(children):
            if child not in seen:
                seen.add(child)
                lifo.append(child)


def post_traversal(expression_dags):
    """Post-order traversal of the nodes of expression DAGs.

    Notes
    -----
    This function also walks through nodes in index expressions
    (e.g., `VariableIndex`s); see ``_make_traversal_children()``.


    """
    seen = set()
    lifo = []
    # Some roots might be same, but they must be visited only once.
    # Keep the original ordering of roots, for deterministic code
    # generation.
    for root in expression_dags:
        if root not in seen:
            seen.add(root)
            lifo.append((root, list(_make_traversal_children(root))))

    while lifo:
        node, deps = lifo[-1]
        for i, dep in enumerate(deps):
            if dep is not None and dep not in seen:
                lifo.append((dep, list(_make_traversal_children(dep))))
                deps[i] = None
                break
        else:
            yield node
            seen.add(node)
            lifo.pop()


# Default to the more efficient pre-order traversal
traversal = pre_traversal


def collect_refcount(expression_dags):
    """Collects reference counts for a multi-root expression DAG.

    Notes
    -----
    This function also collects reference counts of nodes
    in index expressions (e.g., `VariableIndex`s); see
    ``_make_traversal_children()``.

    """
    result = collections.Counter(expression_dags)
    for node in traversal(expression_dags):
        result.update(_make_traversal_children(node))
    return result


def noop_recursive(function):
    """No-op wrapper for functions with overridable recursive calls.

    :arg function: a function with parameters (value, rec), where
                   ``rec`` is expected to be a function used for
                   recursive calls.
    :returns: a function with working recursion and nothing fancy
    """
    def recursive(node):
        return function(node, recursive)
    return recursive


def noop_recursive_arg(function):
    """No-op wrapper for functions with overridable recursive calls
    and an argument.

    :arg function: a function with parameters (value, rec, arg), where
                   ``rec`` is expected to be a function used for
                   recursive calls.
    :returns: a function with working recursion and nothing fancy
    """
    def recursive(node, arg):
        return function(node, recursive, arg)
    return recursive


class Memoizer(object):
    """Caching wrapper for functions with overridable recursive calls.
    The lifetime of the cache is the lifetime of the object instance.

    :arg function: a function with parameters (value, rec), where
                   ``rec`` is expected to be a function used for
                   recursive calls.
    :returns: a function with working recursion and caching
    """
    def __init__(self, function):
        self.cache = {}
        self.function = function

    def __call__(self, node):
        try:
            return self.cache[node]
        except KeyError:
            result = self.function(node, self)
            return self.cache.setdefault(node, result)


class MemoizerArg(object):
    """Caching wrapper for functions with overridable recursive calls
    and an argument.  The lifetime of the cache is the lifetime of the
    object instance.

    :arg function: a function with parameters (value, rec, arg), where
                   ``rec`` is expected to be a function used for
                   recursive calls.
    :returns: a function with working recursion and caching
    """
    def __init__(self, function):
        self.cache = {}
        self.function = function

    def __call__(self, node, arg):
        cache_key = (node, arg)
        try:
            return self.cache[cache_key]
        except KeyError:
            result = self.function(node, self, arg)
            return self.cache.setdefault(cache_key, result)


def reuse_if_untouched(node, self):
    """Reuse if untouched recipe"""
    new_children = tuple(map(self, node.children))
    if new_children == node.children:
        return node
    else:
        return node.reconstruct(*new_children)


def reuse_if_untouched_arg(node, self, arg):
    """Reuse if touched recipe propagating an extra argument"""
    new_children = tuple(map(self, node.children, repeat(arg)))
    if new_children == node.children:
        return node
    else:
        return node.reconstruct(*new_children)


def replace_node(expression: Node, mapping: Mapping[Node, Node], cut: Callable[[Node], bool] | None = None) -> Node:
    """Replace subexpressions simultaneously in an expression DAG.

    Parameters
    ----------
    expression : gem.node.Node
        Root of the expression.
    mapping : collections.abc.Mapping
        Map from nodes to replacements.
    cut : collections.abc.Callable or None
        Skip subexpressions for which this predicate returns true.

    Returns
    -------
    gem.node.Node
        Expression with the specified substitutions.
    """
    def replace(node: Node, rec: Memoizer) -> Node:
        """Replace a node or descend into its children."""
        if cut is not None and cut(node):
            return node
        if node in mapping:
            return mapping[node]
        return reuse_if_untouched(node, rec)

    return Memoizer(replace)(expression)
