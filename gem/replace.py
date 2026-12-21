import functools
import numbers
from collections.abc import Callable, Mapping

from gem import gem
from gem.node import Memoizer, reuse_if_untouched


def replace(
    expression: gem.Node,
    mapping: Mapping[gem.Node, gem.Node],
    cut: Callable[[gem.Node], bool] | None = None,
    return_used: bool = False,
) -> gem.Node:
    """Replace subexpressions using a given mapping.

    Parameters
    ----------
    expression : gem.gem.Node
        A GEM expression.
    mapping : Mapping[gem.gem.Node, gem.gem.Node]
        A mapping containing the substitutions.
    cut : Callable[[gem.gem.Node], bool] | None
        Cutting predicate. If ``cut(node)`` returns ``True``, it is assumed that
        no replacements would take place in the subexpression. Defaults to always
        returning ``False``.
    return_used : bool
        Whether to return the keys in ``mapping`` that were used. This
        can be useful for higher-level checks. Default is ``False``.

    Returns
    -------
    gem.gem.Node | tuple[gem.gem.Node, set]
        The replaced expression, optionally with the set of keys in
        ``mapping`` that were used.
    """
    def maybe_replace(e, self):
        if isinstance(e, gem.Node) and cut(e):
            return e

        try:
            replaced = mapping[e]
        except KeyError:
            return _replace(e, self)
        else:
            used.add(e)
            return replaced

    if cut is None:
        cut = lambda e: False

    replacer = Memoizer(maybe_replace)
    used = set()
    replaced = replacer(expression)
    return (replaced, used) if return_used else replaced


@functools.singledispatch
def _replace(obj, self, /):
    raise TypeError(f"Do not know what to do with {type(obj).__name__}")


_replace.register(gem.Node)(reuse_if_untouched)


@_replace.register
def _(obj: numbers.Number | gem.Index, self, /):
    return obj


@_replace.register
def _(vi: gem.VariableIndex, self, /) -> gem.VariableIndex:
    return type(vi)(self(vi.expression))


@_replace.register
def _(delta: gem.Delta, self, /) -> gem.Node:
    return delta.reconstruct(self(delta.i), self(delta.j))


@_replace.register
def _(node: gem.ComponentTensor | gem.Indexed | gem.IndexSum, self, /) -> gem.Node:
    child, = node.children
    return type(node)(self(child), tuple(map(self, node.multiindex)))


@_replace.register
def _(indexed: gem.FlexiblyIndexed, self, /) -> gem.FlexiblyIndexed:
    variable = self(indexed.variable)
    dim2idxs = tuple(
        (self(offset) if isinstance(offset, gem.Node) else offset,
         tuple((self(i), self(stride)) for i, stride in entries))
        for offset, entries in indexed.dim2idxs
    )
    return type(indexed)(variable, dim2idxs)
