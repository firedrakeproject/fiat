import functools
from collections.abc import Mapping

import gem.gem
import gem.node



@functools.singledispatch
def replace(expr, replace_map):
    raise TypeError


@replace.register(gem.Index)
@replace.register(gem.Literal)
def _(i, rm):
    return i


@replace.register(gem.VariableIndex)
def _(ii, replace_map):
    expr = replace(ii.expression, replace_map)
    return ii.reconstruct(expr)


@replace.register(gem.MathFunction)
def _(mf, rm):
    ch = tuple(replace(i, rm) for i in mf.children)
    return mf.reconstruct(*ch)


@replace.register(gem.Indexed)
def _(node, replace_map):
    try:
        # breakpoint()
        return replace_map[node]
    except KeyError:
        ii = tuple(replace(i, replace_map) for i in node.multiindex)
        return gem.Indexed(node.aggregate, ii)



@replace.register(gem.Operator)
def _(node, replace_map):
    # breakpoint()
    try:
        # breakpoint()
        return replace_map[node]
    except KeyError:
        ch = (replace(c, replace_map) for c in node.children)
        return node.reconstruct(*ch)
    else:
        breakpoint()


# replace_by_name?
def replace_variables(expr, replace_map: Mapping[str, gem.gem.Node]):
    mapper = gem.node.Memoizer(_replace_variables)
    mapper.replace_map = replace_map
    return mapper(expr)


@functools.singledispatch
def _replace_variables(node, self):
    raise AssertionError("cannot handle type %s" % type(node))


_replace_variables.register(gem.gem.Node)(gem.node.reuse_if_untouched)


@_replace_variables.register
def _(var: gem.gem.Variable, self):
    new_var = self.replace_map.get(var.name, var)
    assert var.shape == new_var.shape
    return new_var
