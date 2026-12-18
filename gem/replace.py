import functools
import numbers
from collections.abc import Mapping

from gem import gem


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
    replacer = Replacer(replace_map)
    replaced = replacer(expr)
    return (replaced, replacer.used) if return_used else replaced


class Replacer:
    def __init__(self, replace_map):
        self.replace_map = replace_map
        self.used = set()

    def __call__(self, expr):
        try:
            replaced = self.replace_map[expr]
        except KeyError:
            return self.process(expr)
        else:
            self.used.add(expr)
            return replaced

    @functools.singledispatchmethod
    def process(self, obj, /):
        raise TypeError(f"Do not know what to do with {type(obj).__name__}")

    @process.register(numbers.Number)
    @process.register(gem.Terminal)
    @process.register(gem.Index)
    def _(self, obj, /):
        return obj

    @process.register
    def _(self, vi: gem.VariableIndex, /) -> gem.VariableIndex:
        return type(vi)(self(vi.expression))

    @process.register
    def _(self, node: gem.Node, /) -> gem.Node:
        return node.reconstruct(*(self(c) for c in node.children))

    @process.register
    def _(self, lt: gem.ListTensor, /) -> gem.ListTensor:
        return lt.reconstruct([self(c) for c in lt.children])

    @process.register
    def _(self, ct: gem.ComponentTensor, /) -> gem.ComponentTensor:
        return type(ct)(
            self(ct.expression),
            tuple(self(i) for i in ct.multiindex),
        )

    @process.register
    def _(self, indexed: gem.Indexed, /) -> gem.Indexed:
        return type(indexed)(
            self(indexed.aggregate),
            tuple(self(i) for i in indexed.multiindex),
        )

    @process.register
    def _(self, indexed: gem.FlexiblyIndexed, /) -> gem.FlexiblyIndexed:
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

    @process.register
    def _(self, indexsum: gem.IndexSum, /) -> gem.IndexSum:
        return type(indexsum)(
            self(indexsum.summand),
            tuple(self(i) for i in indexsum.multiindex),
        )
