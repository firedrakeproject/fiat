import functools
import numbers
from collections.abc import Mapping

from gem import gem
from gem.node import Memoizer


def replace(
    expr: gem.Node,
    replace_map: Mapping[gem.Node, gem.Node],
    *,
    return_used: bool = False,
) -> gem.Node:
    """Replace parts of an expression.

    The expression is traversed in a pre-order fashion so the first node
    matching an entry in ``replace_map`` gets swapped out and the traversal
    terminates.

    Parameters
    ----------
    expr : gem.gem.Node
        The expression to apply replacement to.
    replace_map : Mapping[gem.gem.Node, gem.gem.Node]
        Mapping describing the GEM expressions to be replaced.
    return_used : bool
        Whether to return the entries in ``replace_map`` that were used. This
        can be useful for higher-level checks.

    Returns
    -------
    gem.gem.Node | tuple[gem.gem.Node, set]
        The replaced expression, optionally with the set of entries in
        ``replace_map`` that were used.

    """
    def maybe_replace(e, self):
        try:
            replaced = replace_map[e]
        except KeyError:
            return _replace(e, self)
        else:
            used.add(e)
            return replaced

    replacer = Memoizer(maybe_replace)
    used = set()
    replaced = replacer(expr)
    return (replaced, used) if return_used else replaced


@functools.singledispatch
def _replace(obj, self, /):
    raise TypeError(f"Do not know what to do with {type(obj).__name__}")


@_replace.register(numbers.Number)
@_replace.register(gem.Terminal)
@_replace.register(gem.Index)
def _(obj, self, /):
    return obj


@_replace.register
def _(vi: gem.VariableIndex, self, /) -> gem.VariableIndex:
    return type(vi)(self(vi.expression))


@_replace.register
def _(node: gem.Node, self, /) -> gem.Node:
    return node.reconstruct(*(self(c) for c in node.children))


@_replace.register
def _(lt: gem.ListTensor, self, /) -> gem.ListTensor:
    return lt.reconstruct([self(c) for c in lt.children])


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
