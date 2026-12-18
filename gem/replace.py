import functools
import numbers

from gem import gem


def replace(insn, replace_map, *, return_used: bool = False):
    replacer = Replacer(replace_map)
    replaced = replacer(insn)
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
    def process(self, insn):
        raise TypeError("huh, ", type(insn).__name__)

    @process.register(numbers.Number)
    @process.register(gem.Terminal)
    @process.register(gem.Index)
    def _(self, obj, /):
        return obj

    @process.register
    def _(self, vi: gem.VariableIndex, /):
        return type(vi)(self(vi.expression))

    @process.register
    def _(self, node: gem.Node, /):
        if hasattr(node, "multiindex"):
            raise NotImplementedError(type(node).__name__)
        return node.reconstruct(*(self(c) for c in node.children))

    @process.register
    def _(self, ct: gem.ComponentTensor):
        new_expr = self(ct.expression)
        new_ii = tuple(self(i) for i in ct.multiindex)
        return type(ct)(new_expr, new_ii)

    @process.register
    def _(self, lt: gem.ListTensor):
        return lt.reconstruct([self(c) for c in lt.children])

    @process.register
    def _(self, indexed: gem.Indexed):
        new_agg = self(indexed.aggregate)
        new_ii = tuple(self(i) for i in indexed.multiindex)
        return type(indexed)(new_agg, new_ii)

    @process.register
    def _(self, indexed: gem.FlexiblyIndexed, /):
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
    def _(self, indexsum: gem.IndexSum):
        new_ii = tuple(self(i) for i in indexsum.multiindex)
        return type(indexsum)(self(indexsum.summand), new_ii)
