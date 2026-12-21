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
        Cutting predicate. If ``cut(node))`` returns ``True``, it is assumed that
        no replacements would take place in the subexpression. Defaults to always
        returning ``False``.
    return_used : bool
        Whether to return the keys in ``mapping`` that were used. This
        can be useful for higher-level checks. Default is ``False``.

    Returns
    -------
    gem.gem.Node | tuple[gem.gem.Node, set]
        The replaced expression, optionally with the set of keys in
        ``replace_map`` that were used.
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


@_replace.register(numbers.Number)
@_replace.register(gem.Terminal)
@_replace.register(gem.Index)
def _(obj, self, /):
    return obj


@_replace.register
def _(vi: gem.VariableIndex, self, /) -> gem.VariableIndex:
    return type(vi)(self(vi.expression))


@_replace.register
def _(ct: gem.ComponentTensor, self, /) -> gem.ComponentTensor:
    return type(ct)(
        self(ct.expression),
        tuple(self(i) for i in ct.multiindex),
    )


@_replace.register
def _(indexed: gem.Indexed, self, /) -> gem.Indexed:
    return type(indexed)(
        self(indexed.aggregate),
        tuple(self(i) for i in indexed.multiindex),
    )


@_replace.register
def _(indexed: gem.FlexiblyIndexed, self, /) -> gem.FlexiblyIndexed:
    new_var = self(indexed.variable)
    new_dim2idxs = []
    for per_axis in indexed.dim2idxs:
        new_per_axis = [per_axis[0]]  # first entry is an offset
        for entries in per_axis[1:]:
            new_per_axis.append(
                tuple((self(idx), self(stride)) for idx, stride in entries)
            )
        new_dim2idxs.append(tuple(new_per_axis))
    return type(indexed)(new_var, new_dim2idxs)


@_replace.register
def _(indexsum: gem.IndexSum, self, /) -> gem.IndexSum:
    return type(indexsum)(
        self(indexsum.summand),
        tuple(self(i) for i in indexsum.multiindex),
    )
