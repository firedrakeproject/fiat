"""GEM is the intermediate language of TSFC for describing
tensor-valued mathematical expressions and tensor operations.
It is similar to Einstein's notation.

Its design was heavily inspired by UFL, with some major differences:
 - GEM has got nothing FEM-specific.
 - In UFL free indices are just unrolled shape, thus UFL is very
   restrictive about operations on expressions with different sets of
   free indices. GEM is much more relaxed about free indices.

Similarly to UFL, all GEM nodes have 'shape' and 'free_indices'
attributes / properties. Unlike UFL, however, index extents live on
the Index objects in GEM, not on all the nodes that have those free
indices.
"""

import abc
import numbers
from itertools import chain, repeat
from functools import cached_property, partial, reduce
from operator import attrgetter
from numbers import Integral, Number

import numpy
from numpy import asarray

from gem.node import Node as NodeBase, traversal

from FIAT.orientation_utils import Orientation as FIATOrientation


uint_type = numpy.dtype(numpy.uintc)


# TODO: have some sort of Node class that this can inherit from
class MultiIndex(tuple):

    dtype = uint_type

    @property
    def children(self):
        return self

    def reconstruct(self, *args):
        return type(self)(args)

    @cached_property
    def free_indices(self):
        return unique(chain.from_iterable(c.free_indices for c in self.children))


class Node(NodeBase):
    """Abstract GEM node class."""

    __slots__ = ('free_indices', 'dtype')

    def is_equal(self, other):
        """Common subexpression eliminating equality predicate.

        When two (sub)expressions are equal, the children of one
        object are reassigned to the children of the other, so some
        duplicated subexpressions are eliminated.
        """
        result = NodeBase.is_equal(self, other)
        if result:
            self.children = other.children
        return result

    def __str__(self, /) -> str:
        import gem.pprint

        ctx = gem.pprint.Context()
        return gem.pprint.to_str(self, ctx)

    def __getitem__(self, indices):
        try:
            indices = tuple(indices)
        except TypeError:
            indices = (indices, )
        return Indexed(self, indices)

    def __neg__(self):
        return componentwise(Product, as_gem(-1, dtype=self.dtype), self)

    def __add__(self, other):
        return componentwise(Sum, self, as_gem(other, dtype=self.dtype))

    def __radd__(self, other):
        return as_gem(other, dtype=self.dtype).__add__(self)

    def __sub__(self, other):
        return componentwise(Sum, self, -as_gem(other, dtype=self.dtype))

    def __rsub__(self, other):
        return as_gem(other, dtype=self.dtype).__sub__(self)

    def __mul__(self, other):
        return componentwise(Product, self, as_gem(other, dtype=self.dtype))

    def __rmul__(self, other):
        return as_gem(other, dtype=self.dtype).__mul__(self)

    def __matmul__(self, other):
        other = as_gem(other, dtype=self.dtype)
        if not self.shape and not other.shape:
            return Product(self, other)
        elif not (self.shape and other.shape):
            raise ValueError("Both objects must have shape for matmul")
        elif self.shape[-1] != other.shape[0]:
            raise ValueError(f"Mismatching shapes {self.shape} and {other.shape} in matmul")
        *i, k = indices(len(self.shape))
        _, *j = indices(len(other.shape))
        expr = Product(Indexed(self, (*i, k)), Indexed(other, (k, *j)))
        return ComponentTensor(IndexSum(expr, (k, )), (*i, *j))

    def __rmatmul__(self, other):
        return as_gem(other, dtype=self.dtype).__matmul__(self)

    def __abs__(self):
        return componentwise(partial(MathFunction, "abs"), self)

    def __pow__(self, other):
        return componentwise(Power, self, as_gem(other))

    def __lt__(self, other):
        return componentwise(partial(Comparison, "<"), self, as_gem(other, dtype=self.dtype))

    def __gt__(self, other):
        return componentwise(partial(Comparison, ">"), self, as_gem(other, dtype=self.dtype))

    def __le__(self, other):
        return componentwise(partial(Comparison, "<="), self, as_gem(other, dtype=self.dtype))

    def __ge__(self, other):
        return componentwise(partial(Comparison, ">="), self, as_gem(other, dtype=self.dtype))

    @property
    def T(self):
        i = indices(len(self.shape))
        return ComponentTensor(Indexed(self, i), tuple(reversed(i)))

    def __truediv__(self, other):
        other = as_gem(other)
        if other.shape:
            raise ValueError("Denominator must be scalar")
        return componentwise(Division, self, other)

    def __rtruediv__(self, other):
        return as_gem(other).__truediv__(self)

    def __floordiv__(self, other):
        other = as_gem_uint(other)
        if other.shape:
            raise ValueError("Denominator must be scalar")
        return componentwise(FloorDiv, self, other)

    def __rfloordiv__(self, other):
        return as_gem_uint(other).__floordiv__(self)

    def __mod__(self, other):
        other = as_gem_uint(other)
        if other.shape:
            raise ValueError("Denominator must be scalar")
        return componentwise(Remainder, self, other)

    def __rmod__(self, other):
        return as_gem_uint(other).__mod__(self)

    @staticmethod
    def inherit_dtype_from_children(children):
        if any(c.dtype is None for c in children):
            return None
        else:
            return numpy.result_type(*(c.dtype for c in children))


class Terminal(Node):
    """Abstract class for terminal GEM nodes."""

    __slots__ = ('_dtype',)

    children = ()

    is_equal = NodeBase.is_equal

    @property
    def dtype(self):
        """Data type of the node.

        We only need to set dtype (or _dtype) on terminal nodes, and
        other nodes inherit dtype from their children.

        Currently dtype is significant only for nodes under index DAGs
        (DAGs underneath `VariableIndex`s representing indices), and
        `VariableIndex` checks if the dtype of the node that it wraps is
        of uint_type. _assign_dtype() will then assign uint_type to those nodes.

        dtype can be `None` otherwise, and _assign_dtype() will assign
        the default dtype to those nodes.

        """
        if hasattr(self, '_dtype'):
            return self._dtype
        else:
            raise AttributeError(f"Must set _dtype on terminal node, {type(self)}")


class NonIndexTerminal(Terminal):

    free_indices = ()
    loop_indices = ()


class NonTerminal(Node):
    """A non-terminal node."""

    __slots__ = ('children', '_dtype')

    @property
    def dtype(self):
        if not hasattr(self, "_dtype"):
            self._dtype = self.inherit_dtype_from_children(self.children)
        return self._dtype


class Scalar(Node):
    """Abstract class for scalar-valued GEM nodes."""

    __slots__ = ()

    shape = ()


class Failure(NonIndexTerminal):
    """Abstract class for failure GEM nodes."""

    __slots__ = ('shape', 'exception')
    __front__ = ('shape', 'exception')

    def __init__(self, shape, exception):
        self.shape = shape
        self.exception = exception
        self._dtype = None


class Constant(NonIndexTerminal):
    """Abstract base class for constant types.

    Convention:
     - array: numpy array of values
     - value: int, float or complex value (scalars only)
    """
    pass


class Zero(Constant):
    """Symbolic zero tensor"""

    __slots__ = ('shape',)
    __front__ = ('shape',)
    __back__ = ('dtype',)

    def __init__(self, shape=(), dtype=None):
        self.shape = shape

        # quite ick, but should always be fine to do
        if dtype is None:
            dtype = uint_type

        self._dtype = dtype

    @property
    def value(self):
        assert not self.shape
        if self.dtype:
            return numpy.array(0, dtype=self.dtype).item()
        else:
            return 0.0


class Identity(Constant):
    """Identity matrix"""

    __slots__ = ('dim',)
    __front__ = ('dim',)
    __back__ = ('dtype',)

    def __init__(self, dim, dtype=None):
        self.dim = dim
        self._dtype = dtype

    @property
    def shape(self):
        return (self.dim, self.dim)

    @property
    def array(self):
        return numpy.eye(self.dim, dtype=self.dtype)


class Literal(Constant):
    """Tensor-valued constant"""

    __slots__ = ('array',)
    __front__ = ('array',)
    __back__ = ('dtype',)

    def __new__(cls, array, dtype=None):
        array = asarray(array)
        if dtype is not None:
            array = array.astype(dtype)

        if (array == 0).all():
            return Zero(array.shape, dtype=dtype)

        self = super(Literal, cls).__new__(cls)
        self.array = array
        return self

    @property
    def _dtype(self):
        return self.array.dtype

    def is_equal(self, other):
        if type(self) is not type(other):
            return False
        if self.shape != other.shape or self.dtype != other.dtype:
            return False
        return numpy.array_equal(self.array, other.array)

    def get_hash(self):
        return hash((type(self), self.shape, self.dtype, tuple(self.array.flat)))

    @property
    def value(self):
        assert self.shape == ()
        return self.array.item()

    @property
    def shape(self):
        return self.array.shape

    def __bool__(self):
        return bool(self.value)


class Tensor(NonIndexTerminal):
    __slots__ = ('name', 'shape')
    __front__ = ('name', 'shape')
    __back__ = ('dtype',)

    def __init__(self, name, shape, dtype=None):
        self.name = name
        self.shape = shape
        self._dtype = dtype


class Variable(Tensor):
    """Symbolic tensor that is a kernel argument."""


class Temporary(Tensor):
    """Symbolic tensor that only exists inside a kernel."""


class Operator(NonTerminal):
    """An operator."""

    __slots__ = ("_free_indices_cached",)

    @property
    def free_indices(self):
        if not hasattr(self, "_free_indices_cached"):
            ii = unique(chain.from_iterable(c.free_indices for c in self.children))
            self._free_indices_cached = ii
        return self._free_indices_cached


class Sum(Scalar, Operator):

    def __new__(cls, *args):
        try:
            a, b = args
        except ValueError:
            # Handle more than two arguments
            return reduce(Sum, args)
        assert not a.shape
        assert not b.shape

        # Constant folding
        if isinstance(a, Zero):
            return b
        elif isinstance(b, Zero):
            return a

        if isinstance(a, Constant) and isinstance(b, Constant):
            return Literal(a.value + b.value, dtype=Node.inherit_dtype_from_children((a, b)))

        self = super(Sum, cls).__new__(cls)
        self.children = a, b
        return self


class Product(Scalar, Operator):

    def __new__(cls, *args):
        try:
            a, b = args
        except ValueError:
            # Handle more than two arguments
            return one if len(args) == 0 else reduce(Product, args)
        assert not a.shape
        assert not b.shape

        # Constant folding
        if isinstance(a, Zero) or isinstance(b, Zero):
            return Zero()

        if isinstance(a, Literal) and a.value == 1:
            return b
        if isinstance(b, Literal) and b.value == 1:
            return a

        if isinstance(a, Constant) and isinstance(b, Constant):
            return Literal(a.value * b.value, dtype=Node.inherit_dtype_from_children((a, b)))

        self = super(Product, cls).__new__(cls)
        self.children = a, b
        return self


class Division(Scalar, Operator):

    def __new__(cls, a, b):
        assert not a.shape
        assert not b.shape

        # Constant folding
        if isinstance(b, Zero):
            raise ValueError("division by zero")
        if isinstance(a, Zero):
            return Zero()

        if b == one:
            return a

        if isinstance(a, Constant) and isinstance(b, Constant):
            # Let NumPy infer the dtype from the quotient. Inheriting the
            # dtype of integer operands would truncate the result.
            return Literal(a.value / b.value)

        self = super(Division, cls).__new__(cls)
        self.children = a, b
        return self


class FloorDiv(Scalar, Operator):

    def __new__(cls, a, b):
        assert not a.shape
        assert not b.shape
        dtype = Node.inherit_dtype_from_children((a, b))
        if dtype != uint_type:
            raise ValueError(f"dtype ({dtype}) != unit_type ({uint_type})")
        # Constant folding
        if isinstance(b, Zero):
            raise ValueError("division by zero")
        if isinstance(a, Zero):
            return Zero(dtype=dtype)
        if isinstance(b, Constant) and b.value == 1:
            return a
        if isinstance(a, Constant) and isinstance(b, Constant):
            return Literal(a.value // b.value, dtype=dtype)
        self = super(FloorDiv, cls).__new__(cls)
        self.children = a, b
        return self


class Remainder(Scalar, Operator):

    def __new__(cls, a, b):
        assert not a.shape
        assert not b.shape
        dtype = Node.inherit_dtype_from_children((a, b))
        if dtype != uint_type:
            raise ValueError(f"dtype ({dtype}) != uint_type ({uint_type})")
        # Constant folding
        if isinstance(b, Zero):
            raise ValueError("division by zero")
        if isinstance(a, Zero):
            return Zero(dtype=dtype)
        if isinstance(b, Constant) and b.value == 1:
            return Zero(dtype=dtype)
        if isinstance(a, Constant) and isinstance(b, Constant):
            return Literal(a.value % b.value, dtype=dtype)
        self = super(Remainder, cls).__new__(cls)
        self.children = a, b
        return self


class Power(Scalar, Operator):

    def __new__(cls, base, exponent):
        assert not base.shape
        assert not exponent.shape
        dtype = Node.inherit_dtype_from_children((base, exponent))

        # Constant folding
        if isinstance(base, Zero):
            if isinstance(exponent, Zero):
                raise ValueError("cannot solve 0^0")
            return Zero(dtype=dtype)
        elif isinstance(exponent, Zero):
            return Literal(1, dtype=dtype)
        elif isinstance(base, Constant) and isinstance(exponent, Constant):
            return Literal(base.value ** exponent.value, dtype=dtype)

        self = super(Power, cls).__new__(cls)
        self.children = base, exponent
        return self


class MathFunction(Scalar, Operator):
    __slots__ = ('name',)
    __front__ = ('name',)

    def __new__(cls, name, *args):
        assert isinstance(name, str)
        assert all(arg.shape == () for arg in args)

        if name in {'conj', 'real', 'imag'}:
            arg, = args
            if isinstance(arg, Zero):
                return arg

        self = super(MathFunction, cls).__new__(cls)
        self.name = name
        self.children = args
        return self


class MinValue(Scalar, Operator):

    def __init__(self, a, b):
        assert not a.shape
        assert not b.shape

        self.children = a, b


class MaxValue(Scalar, Operator):

    def __init__(self, a, b):
        assert not a.shape
        assert not b.shape

        self.children = a, b


class Comparison(Scalar, Operator):
    __slots__ = ('operator',)
    __front__ = ('operator',)

    def __init__(self, op, a, b):
        assert not a.shape
        assert not b.shape

        if op not in [">", ">=", "==", "!=", "<", "<="]:
            raise ValueError("invalid operator")

        self.operator = op
        self.children = a, b

    @property
    def dtype(self):
        return None  # Do not inherit dtype from children.


class LogicalNot(Scalar, Operator):

    def __init__(self, expression):
        assert not expression.shape

        self.children = expression,


class LogicalAnd(Scalar, Operator):

    def __init__(self, a, b):
        assert not a.shape
        assert not b.shape

        self.children = a, b


class LogicalOr(Scalar, Operator):

    def __init__(self, a, b):
        assert not a.shape
        assert not b.shape

        self.children = a, b


class Conditional(Scalar, Operator):

    def __new__(cls, condition, then, else_):
        assert not condition.shape
        assert then.shape == else_.shape == ()

        # If both branches are the same, just return one of them.  In
        # particular, this will help constant-fold zeros.
        if then == else_:
            return then

        self = super(Conditional, cls).__new__(cls)
        self.children = condition, then, else_
        return self

    @cached_property
    def dtype(self):
        _, then, else_ = self.children
        return Node.inherit_dtype_from_children((then, else_))


class IndexBase(Scalar, Terminal):
    """Abstract base class for indices."""

    _dtype = uint_type

    # Not true object count, just for naming purposes
    _count = 0


class Index(IndexBase):
    """Free index"""

    __slots__ = ('name', 'extent', 'count')
    __front__ = ('name', 'extent', 'count')

    def __init__(self, name=None, extent=None):
        if name is not None and not isinstance(name, str):
            raise TypeError("Index name must be a string")

        self.name = name
        IndexBase._count += 1
        self.count = IndexBase._count
        self.extent = extent

    @property
    def free_indices(self):
        return (self,)

    def set_extent(self, value):
        # Set extent, check for consistency
        if self.extent is None:
            self.extent = value
        elif self.extent != value:
            raise ValueError("Inconsistent index extents!")

    def __str__(self):
        return f"i_{self.count}" if self.name is None else self.name

    def __repr__(self):
        return f"Index({self.count})" if self.name is None else f"Index({self.name})"

    def __lt__(self, other):
        # Allow sorting of free indices in Python 3
        return self.count < other.count

    def __getstate__(self):
        return self.name, self.extent, self.count

    def __setstate__(self, state):
        self.name, self.extent, self.count = state


class VariableIndex(IndexBase):
    """An index that is constant during a single execution of the
    kernel, but whose value is not known at compile time."""

    __slots__ = ('children',)

    def __init__(self, expression):
        expression = as_gem_uint(expression)
        assert not expression.shape
        if expression.dtype != uint_type:
            raise ValueError(f"expression.dtype ({expression.dtype}) != uint_type ({uint_type})")
        self.children = (expression,)

    @property
    def expression(self):
        expr, = self.children
        return expr

    @property
    def free_indices(self):
        return self.expression.free_indices

    def __repr__(self):
        return f"{type(self).__name__}({self.expression})"

    def __reduce__(self):
        return type(self), (self.expression,)


class Indexed(Scalar, NonTerminal):
    def __new__(cls, aggregate, multiindex):
        assert not isinstance(aggregate, Index)
        # Accept numpy or any integer, but cast to int.
        multiindex = MultiIndex(
            as_gem_uint(i) if isinstance(i, Integral) else i
            for i in multiindex
        )

        # Set index extents from shape
        assert len(aggregate.shape) == len(multiindex)
        for index, extent in zip(multiindex, aggregate.shape):
            assert not index.shape
            if isinstance(index, Index):
                index.set_extent(extent)

        # Empty multiindex
        if not multiindex:
            return aggregate

        # Zero folding
        if isinstance(aggregate, Zero):
            return Zero(dtype=aggregate.dtype)

        # Simplify Indexed(ComponentTensor(Indexed(C, kk), jj), ii) -> Indexed(C, ll)
        # This pattern corresponds to an index replacement rule jj -> ii applied to
        # the innermost multiindex kk to produce ll.
        #
        # For example, consider
        #
        #   {A[i1, i2] | i2}[i3]  ->  A[i1, i3]
        #
        # ii = i3
        # jj = i2
        # kk = i1, i2
        #
        # jj -> ii = {i2 -> i3}
        # (applied to kk)
        # i1, i2 -> i1, i3
        #
        # This is only allowed when the innermost indices (jj, kk) are Index
        # objects, not something variable.
        if (
            isinstance(aggregate, ComponentTensor)
            and isinstance(aggregate.expression, Indexed)
        ):
            ii = multiindex
            B, jj = aggregate.children
            C, kk = B.children
            ff = C.free_indices
            if (
                not any(isinstance(i, VariableIndex) for i in chain(jj, kk))
                and not any((j in ff) for j in jj)
            ):
                # Only replace indices that are not present in C
                rep = dict(zip(jj, ii))
                ll = MultiIndex(rep.get(k, k) for k in kk)
                aggregate = C
                multiindex = ll

        # All indices fixed
        if all(isinstance(i, Constant) for i in multiindex):
            ii = tuple(i.value for i in multiindex)
            if isinstance(aggregate, Constant):
                return Literal(aggregate.array[ii], dtype=aggregate.dtype)
            elif isinstance(aggregate, ListTensor):
                return aggregate.array[ii]

        self = super(Indexed, cls).__new__(cls)
        self.children = (aggregate, multiindex)

        new_indices = []
        for i in multiindex:
            if isinstance(i, IndexBase):
                new_indices.extend(i.free_indices)
        self.free_indices = unique(aggregate.free_indices + tuple(new_indices))

        return self

    @property
    def aggregate(self):
        agg, _ = self.children
        return agg

    @property
    def multiindex(self):
        _, ii = self.children
        return ii

    def index_ordering(self):
        """Running indices in the order of indexing in this node."""
        free_indices = []
        for i in self.multiindex:
            if isinstance(i, Index):
                free_indices.append(i)
            elif isinstance(i, VariableIndex):
                free_indices.extend(i.expression.free_indices)
        return tuple(free_indices)


def FlexiblyIndexed(variable, dim2idxs):
    """Construct a flexibly indexed node.

    Parameters
    ----------
    variable : Node
        `Node` that has a shape.
    dim2idxs : tuple
        Tuple of (offset, ((index, stride), (...), ...)) mapping indices,
        where offset is {Node, int}, index is {Index, VariableIndex, int}, and
        stride is {Node, int}.

    For example, if ``variable`` is rank two, and ``dim2idxs`` is

        ((1, ((i, 12), (j, 4), (k, 1))), (0, ()))

    then this corresponds to the indexing:

        variable[1 + i*12 + j*4 + k][0]

    """
    ii = []
    for per_dim in dim2idxs:
        off, idx_stride = per_dim
        ii.append(VariableIndex(off + sum(idx*stride for idx, stride in idx_stride)))
    return Indexed(variable, ii)


# class FlexiblyIndexed(Scalar):
#     """Flexible indexing of :py:class:`Variable`s to implement views and
#     reshapes (splitting dimensions only)."""
#
#     __slots__ = ('children', 'dim2idxs', 'indirect_children')
#     __back__ = ('dim2idxs',)
#
#     def __init__(self, variable, dim2idxs):
#         """Construct a flexibly indexed node.
#
#         Parameters
#         ----------
#         variable : Node
#             `Node` that has a shape.
#         dim2idxs : tuple
#             Tuple of (offset, ((index, stride), (...), ...)) mapping indices,
#             where offset is {Node, int}, index is {Index, VariableIndex, int}, and
#             stride is {Node, int}.
#
#         For example, if ``variable`` is rank two, and ``dim2idxs`` is
#
#             ((1, ((i, 12), (j, 4), (k, 1))), (0, ()))
#
#         then this corresponds to the indexing:
#
#             variable[1 + i*12 + j*4 + k][0]
#
#         """
#         assert variable.shape
#         assert len(variable.shape) == len(dim2idxs)
#         dim2idxs_ = []
#         free_indices = []
#         for dim, (offset, idxs) in zip(variable.shape, dim2idxs):
#             offset_ = offset
#             idxs_ = []
#             last = 0
#             if isinstance(offset, Node):
#                 free_indices.extend(offset.free_indices)
#             for index, stride in idxs:
#                 if isinstance(index, Index):
#                     assert index.extent is not None
#                     free_indices.append(index)
#                     idxs_.append((index, stride))
#                     last += (index.extent - 1) * stride
#                 elif isinstance(index, VariableIndex):
#                     base_indices = index.expression.free_indices
#                     assert all(base_index.extent is not None for base_index in base_indices)
#                     free_indices.extend(base_indices)
#                     idxs_.append((index, stride))
#                     # last += (unknown_extent - 1) * stride
#                 elif isinstance(index, int):
#                     if not isinstance(offset, Integral):
#                         raise NotImplementedError(f"Found non-Integral offset : {offset}")
#                     if isinstance(stride, Constant):
#                         offset_ += index * stride.value
#                     else:
#                         offset_ += index * stride
#                 else:
#                     raise ValueError("Unexpected index type for flexible indexing")
#                 if isinstance(stride, Node):
#                     free_indices.extend(stride.free_indices)
#             if dim is not None and isinstance(offset_ + last, Integral) and offset_ + last >= dim:
#                 raise ValueError("Offset {0} and indices {1} exceed dimension {2}".format(offset, idxs, dim))
#             dim2idxs_.append((offset_, tuple(idxs_)))
#         self.children = (variable,)
#         self.dim2idxs = tuple(dim2idxs_)
#         self.free_indices = unique(free_indices)
#         indirect_children = []
#         for offset, idxs in self.dim2idxs:
#             if isinstance(offset, Node):
#                 indirect_children.append(offset)
#             for idx, stride in idxs:
#                 if isinstance(idx, VariableIndex):
#                     indirect_children.append(idx.expression)
#                 if isinstance(stride, Node):
#                     indirect_children.append(stride)
#         self.indirect_children = tuple(indirect_children)
#
#     @property
#     def variable(self):
#         var, = self.children
#         return var
#
#     def index_ordering(self):
#         """Running indices in the order of indexing in this node."""
#         free_indices = []
#         for offset, idxs in self.dim2idxs:
#             if isinstance(offset, Node):
#                 free_indices.extend(offset.free_indices)
#             for index, stride in idxs:
#                 if isinstance(index, Index):
#                     free_indices.append(index)
#                 elif isinstance(index, VariableIndex):
#                     free_indices.extend(index.expression.free_indices)
#                 if isinstance(stride, Node):
#                     free_indices.extend(stride.free_indices)
#         return tuple(free_indices)


class ComponentTensor(NonTerminal):
    __slots__ = ('multiindex', 'shape')

    def __new__(cls, expression, multiindex):
        assert not expression.shape

        multiindex = MultiIndex(multiindex)

        # Empty multiindex
        if not multiindex:
            return expression

        # Collect shape
        shape = tuple(index.extent for index in multiindex)
        assert all(s >= 0 for s in shape)

        # Zero folding
        if isinstance(expression, Zero):
            return Zero(shape, dtype=expression.dtype)

        # Index folding
        if isinstance(expression, Indexed):
            child = expression.aggregate
            # Simplify ComponentTensor(Indexed(child, i), i) -> child
            # Only fold if the child does not depend on the multiindex
            if multiindex == expression.multiindex and not (set(multiindex.free_indices) & set(child.free_indices)):
                return child

        self = super(ComponentTensor, cls).__new__(cls)
        self.children = (expression, multiindex)
        self.multiindex = multiindex
        self.shape = shape

        # Collect free indices
        assert set(multiindex) <= set(expression.free_indices)
        self.free_indices = unique(set(expression.free_indices) - set(multiindex))

        return self

    @property
    def expression(self):
        expr, ii = self.children
        return expr


class IndexSum(Scalar, NonTerminal):
    __slots__ = ('multiindex',)

    def __new__(cls, summand, multiindex):
        # Sum zeros
        assert not summand.shape
        if isinstance(summand, Zero):
            return summand

        # Unroll singleton sums
        unroll = tuple(index for index in multiindex if index.extent <= 1)
        if unroll:
            assert numpy.prod([index.extent for index in unroll]) == 1
            summand = Indexed(ComponentTensor(summand, unroll),
                              (0,) * len(unroll))
            multiindex = MultiIndex(index for index in multiindex
                                    if index not in unroll)

        # No indices case
        multiindex = MultiIndex(multiindex)
        if not multiindex:
            return summand

        # Flatten nested sums
        if isinstance(summand, IndexSum):
            A = summand.summand
            return IndexSum(A, summand.multiindex + multiindex)

        self = super(IndexSum, cls).__new__(cls)
        self.children = (summand, multiindex)
        self.multiindex = multiindex

        # Collect shape and free indices
        assert set(multiindex) <= set(summand.free_indices)
        self.free_indices = unique(set(summand.free_indices) - set(multiindex))

        return self

    @property
    def summand(self):
        s, ii = self.children
        return s


class ListTensor(NonTerminal):
    __slots__ = ("array", "_free_indices_cached")

    def __new__(cls, array):
        array = asarray(array)
        assert numpy.prod(array.shape)
        dtype = Node.inherit_dtype_from_children(tuple(array.flat))

        # Handle children with shape
        e0 = array.flat[0]
        child_shape = e0.shape
        assert all(elem.shape == child_shape for elem in array.flat)

        # Simplify [tensor[multiindex, j] for j in range(n)] -> partial_indexed(tensor, multiindex)
        if all(isinstance(elem, Indexed) for elem in array.flat):
            tensor = e0.children[0]
            if all(elem.children[0] == tensor for elem in array.flat[1:]):
                # Extract maximal subset of leading indices that is common over all array entries
                multiindex = tuple(e0.multiindex)
                for elem in array.flat[1:]:
                    while elem.multiindex[:len(multiindex)] != multiindex:
                        multiindex = multiindex[:-1]
                    if len(multiindex) == 0:
                        break
                index_shape = tuple(i.extent if isinstance(i, Index) else 1 for i in multiindex)
                if index_shape + array.shape + child_shape == tensor.shape:
                    if all(elem.multiindex[len(multiindex):] == idx for idx, elem in numpy.ndenumerate(array)):
                        return partial_indexed(tensor, multiindex)

        # Simplify [tensor[j, ...] for j in range(n)] -> tensor
        if all(isinstance(elem, ComponentTensor) and isinstance(elem.children[0], Indexed)
               for elem in array.flat):
            tensor = e0.children[0].children[0]
            if array.shape + child_shape == tensor.shape:
                if all(elem.children[0].children[0] == tensor for elem in array.flat[1:]):
                    if all(elem.children[0].multiindex == idx + elem.multiindex
                           for idx, elem in numpy.ndenumerate(array)):
                        return tensor

        # Flatten nested ListTensors
        if all(isinstance(elem, ListTensor) for elem in array.flat):
            return ListTensor(asarray([elem.array for elem in array.flat]).reshape(array.shape + child_shape))

        if child_shape:
            # Destroy structure
            direct_array = numpy.empty(array.shape + child_shape, dtype=object)
            for alpha, elem in numpy.ndenumerate(array):
                for beta in numpy.ndindex(child_shape):
                    direct_array[alpha + beta] = Indexed(elem, beta)
            array = direct_array

        # Constant folding
        if all(isinstance(elem, Constant) for elem in array.flat):
            return Literal(numpy.vectorize(attrgetter('value'))(array), dtype=dtype)

        self = super(ListTensor, cls).__new__(cls)
        self.array = array
        return self

    @property
    def children(self):
        return tuple(self.array.flat)

    @property
    def free_indices(self):
        if not hasattr(self, "_free_indices_cached"):
            ii = unique(chain.from_iterable(c.free_indices for c in self.children))
            self._free_indices_cached = ii
        return self._free_indices_cached

    @property
    def shape(self):
        return self.array.shape

    def __reduce__(self):
        return type(self), (self.array,)

    def reconstruct(self, *args):
        return ListTensor(asarray(args).reshape(self.array.shape))

    def __repr__(self):
        return "ListTensor(%r)" % self.array.tolist()

    def is_equal(self, other):
        """Common subexpression eliminating equality predicate."""
        if type(self) is not type(other):
            return False
        if numpy.array_equal(self.array, other.array):
            self.array = other.array
            return True
        return False

    def get_hash(self):
        return hash((type(self), self.shape, self.children))


class Concatenate(NonTerminal):
    """Flattens and concatenates GEM expressions by shape.

    Similar to what UFL MixedElement does to value shape.  For
    example, if children have shapes (2, 2), (), and (3,) then the
    concatenated expression has shape (8,).
    """
    __slots__ = ("_free_indices_cached",)

    def __new__(cls, *children):
        dtype = Node.inherit_dtype_from_children(children)
        if all(isinstance(child, Zero) for child in children):
            size = int(sum(numpy.prod(child.shape, dtype=int) for child in children))
            return Zero((size,), dtype=dtype)

        self = super(Concatenate, cls).__new__(cls)
        self.children = children
        return self

    @property
    def free_indices(self):
        if not hasattr(self, "_free_indices_cached"):
            ii = unique(chain.from_iterable(c.free_indices for c in self.children))
            self._free_indices_cached = ii
        return self._free_indices_cached

    @property
    def shape(self):
        return (int(sum(numpy.prod(child.shape, dtype=int) for child in self.children)),)


class Delta(Scalar, NonIndexTerminal):
    __slots__ = ('i', 'j')
    __front__ = ('i', 'j')
    __back__ = ('dtype',)

    def __new__(cls, i, j, dtype=None):
        if isinstance(i, tuple) and isinstance(j, tuple):
            # Handle multiindices
            return Product(*map(Delta, i, j, repeat(dtype)))

        if isinstance(i, numbers.Number):
            i = Literal(i)
        if isinstance(j, numbers.Number):
            j = Literal(j)

        assert not i.shape
        assert not j.shape

        # Fixed indices
        if isinstance(i, Constant) and isinstance(j, Constant):
            if i.value == j.value:
                return one
            else:
                return Zero()

        self = super(Delta, cls).__new__(cls)
        self.i = i
        self.j = j
        # Set up free indices
        free_indices = [index for index in (i, j) if isinstance(index, Index)]
        self.free_indices = tuple(unique(free_indices))
        self._dtype = dtype
        return self

    def reconstruct(self, *args):
        return Delta(*args, dtype=self.dtype)


class Inverse(Operator):
    """The inverse of a square matrix."""
    __slots__ = ('shape',)

    def __new__(cls, tensor):
        assert len(tensor.shape) == 2
        assert tensor.shape[0] == tensor.shape[1]

        # Invert 1x1 matrix
        if tensor.shape == (1, 1):
            multiindex = (Index(), Index())
            return ComponentTensor(Division(one, Indexed(tensor, multiindex)), multiindex)

        self = super(Inverse, cls).__new__(cls)
        self.children = (tensor,)
        self.shape = tensor.shape

        return self

    @property
    def tensor(self):
        ten, = self.children
        return ten


class Solve(Operator):
    """Solution of a square matrix equation with (potentially) multiple right hand sides.

    Represents the X obtained by solving AX = B.
    """
    __slots__ = ('shape',)

    def __init__(self, A, B):
        # Shape requirements
        assert B.shape
        assert len(A.shape) == 2
        assert A.shape[0] == A.shape[1]
        assert A.shape[0] == B.shape[0]

        self.children = (A, B)
        self.shape = A.shape[1:] + B.shape[1:]

    @property
    def A(self):
        a, _ = self.children
        return a

    @property
    def B(self):
        _, b = self.children
        return b


class OrientationVariableIndex(VariableIndex, FIATOrientation):
    """VariableIndex representing a fiat orientation.

    Notes
    -----
    In the current implementation, we need to extract
    `VariableIndex.expression` as index arithmetic
    is not supported (indices are not `Node`).

    """

    def __floordiv__(self, other):
        other = other.expression if isinstance(other, VariableIndex) else as_gem_uint(other)
        return type(self)(FloorDiv(self.expression, other))

    def __rfloordiv__(self, other):
        other = other.expression if isinstance(other, VariableIndex) else as_gem_uint(other)
        return type(self)(FloorDiv(other, self.expression))

    def __mod__(self, other):
        other = other.expression if isinstance(other, VariableIndex) else as_gem_uint(other)
        return type(self)(Remainder(self.expression, other))

    def __rmod__(self, other):
        other = other.expression if isinstance(other, VariableIndex) else as_gem_uint(other)
        return type(self)(Remainder(other, self.expression))


def unique(indices):
    """Sorts free indices and eliminates duplicates.

    :arg indices: iterable of indices
    :returns: sorted tuple of unique free indices
    """
    return tuple(sorted(set(indices), key=lambda index: index.count))


def index_sum(expression, indices):
    """Eliminates indices from the free indices of an expression by
    summing over them.  Skips any index that is not a free index of
    the expression."""
    multiindex = tuple(index for index in indices
                       if index in expression.free_indices)
    return IndexSum(expression, multiindex)


def partial_indexed(tensor, indices):
    """Generalised indexing into a tensor by eating shape off the front.
    The number of indices may be less than or equal to the rank of the tensor,
    so the result may have a non-empty shape.

    :arg tensor: tensor-valued GEM expression
    :arg indices: indices, at most as many as the rank of the tensor
    :returns: a potentially tensor-valued expression
    """
    if len(indices) == 0:
        return tensor
    elif len(indices) < len(tensor.shape):
        rank = len(tensor.shape) - len(indices)
        shape_indices = tuple(Index() for i in range(rank))
        return ComponentTensor(
            Indexed(tensor, indices + shape_indices),
            shape_indices)
    elif len(indices) == len(tensor.shape):
        return Indexed(tensor, indices)
    else:
        raise ValueError("More indices than rank!")


def strides_of(shape):
    """Calculate cumulative strides from per-dimension capacities.

    For example:

        [2, 3, 4] ==> [12, 4, 1]

    """
    temp = numpy.flipud(numpy.cumprod(numpy.flipud(list(shape)[1:])))
    return list(temp) + [1]


def decompose_variable_view(expression):
    """Extract information from a shaped node.
       Decompose ComponentTensor + FlexiblyIndexed."""
    if (isinstance(expression, (Variable, Inverse, Solve))):
        variable = expression
        indexes = tuple(Index(extent=extent) for extent in expression.shape)
        dim2idxs = tuple((0, ((index, 1),)) for index in indexes)
    elif isinstance(expression, ComponentTensor):
        variable = expression
        indexes = expression.multiindex
        dim2idxs = tuple((0, ((index, 1),)) for index in indexes)
    else:
        raise ValueError("Cannot handle {} objects.".format(type(expression).__name__))

    return variable, dim2idxs, indexes


def reshape(expression, *shapes):
    """Reshape a variable (splitting indices only).

    :arg expression: view of a :py:class:`Variable`
    :arg shapes: one shape tuple for each dimension of the variable.
    """
    variable, dim2idxs, indexes = decompose_variable_view(expression)
    assert len(indexes) == len(shapes)
    shape_of = dict(zip(indexes, shapes))

    dim2idxs_ = []
    indices = [[] for _ in range(len(indexes))]
    for offset, idxs in dim2idxs:
        idxs_ = []
        for idx in idxs:
            index, stride = idx
            assert isinstance(index, Index)
            dim = index.extent
            shape = shape_of[index]
            if dim is not None and numpy.prod(shape) != dim:
                raise ValueError("Shape {} does not match extent {}.".format(shape, dim))
            strides = strides_of(shape)
            for extent, stride_ in zip(shape, strides):
                index_ = Index(extent=extent)
                idxs_.append((index_, stride_ * stride))
                indices[indexes.index(index)].append(index_)
        dim2idxs_.append((offset, tuple(idxs_)))

    expr = FlexiblyIndexed(variable, tuple(dim2idxs_))
    return ComponentTensor(expr, tuple(chain.from_iterable(indices)))


def view(expression, *slices):
    """View a part of a shaped object.

    :arg expression: a node that has a shape
    :arg slices: one slice object for each dimension of the expression.
    """
    variable, dim2idxs, indexes = decompose_variable_view(expression)
    assert len(indexes) == len(slices)
    slice_of = dict(zip(indexes, slices))

    dim2idxs_ = []
    indices = [None] * len(slices)
    for offset, idxs in dim2idxs:
        offset_ = offset
        idxs_ = []
        for idx in idxs:
            index, stride = idx
            assert isinstance(index, Index)
            dim = index.extent
            s = slice_of[index]
            start = s.start or 0
            stop = s.stop or dim
            if stop is None:
                raise ValueError("Unknown extent!")
            if dim is not None and stop > dim:
                raise ValueError("Slice exceeds dimension extent!")
            step = s.step or 1
            offset_ += start * stride
            extent = 1 + (stop - start - 1) // step
            index_ = Index(extent=extent)
            indices[indexes.index(index)] = index_
            idxs_.append((index_, step * stride))
        dim2idxs_.append((offset_, tuple(idxs_)))

    expr = FlexiblyIndexed(variable, tuple(dim2idxs_))
    return ComponentTensor(expr, tuple(indices))


# Static one object for quicker constant folding
one = Literal(1.0)


# Syntax sugar
def indices(n):
    """Make some :class:`Index` objects.

    :arg n: The number of indices to make.
    :returns: A tuple of `n` :class:`Index` objects.
    """
    return tuple(Index() for _ in range(n))


def componentwise(op, *exprs):
    """Apply gem op to exprs component-wise and wrap up in a ComponentTensor.

    :arg op: function that returns a gem Node.
    :arg exprs: expressions to apply op to.
    :raises ValueError: if the expressions have mismatching shapes.
    :returns: New gem Node constructed from op.

    Each expression must either have the same shape, or else be
    scalar. Shaped expressions are indexed, the op is applied to the
    scalar expressions and the result is wrapped up in a ComponentTensor.
    If every expression is scalar, the op is applied to them directly.

    """
    if not any(e.shape for e in exprs):
        return op(*exprs)
    shapes = set(e.shape for e in exprs)
    if len(shapes - {()}) > 1:
        raise ValueError("expressions must have matching shape (or else be scalar)")
    shape = max(shapes)
    i = indices(len(shape))
    exprs = tuple(Indexed(e, i) if e.shape else e for e in exprs)
    return ComponentTensor(op(*exprs), i)


def as_gem(expr, dtype=None):
    """Attempt to convert an expression into GEM of scalar type.

    Parameters
    ----------
    expr : Node or Number
        The expression.
    dtype : numpy.dtype, optional
        The dtype of the node that ``expr`` combines with. A number then
        converts to the smallest dtype that holds both its value and
        ``dtype``. Without ``dtype``, numpy infers the dtype from the number.

    Returns
    -------
    Node
        A GEM representation of the expression.

    Raises
    ------
    ValueError
        If conversion was not possible.

    """
    if isinstance(expr, Node):
        return expr
    elif isinstance(expr, Number):
        if dtype is not None:
            dtype = numpy.result_type(dtype, numpy.min_scalar_type(expr))
        return Literal(expr, dtype=dtype)
    elif isinstance(expr, (bool, numpy.bool)):
        return Literal(bool(expr))
    elif isinstance(expr, numpy.ndarray):
        if expr.dtype == object:
            expr = numpy.vectorize(as_gem)(expr)
            return ListTensor(expr)
        else:
            return Literal(expr)
    else:
        raise ValueError("Do not know how to convert %r to GEM" % expr)


def sqrt(x):
    """The square root of a GEM scalar, which compiles to a call of sqrt instead of pow."""
    x = as_gem(x)
    if isinstance(x, Constant):
        return Literal(numpy.sqrt(x.value))
    return MathFunction("sqrt", x)


def as_gem_uint(expr):
    """Attempt to convert an expression into GEM of uint type.

    Parameters
    ----------
    expr : Node or Integral
        The expression.

    Returns
    -------
    Node
        A GEM representation of the expression.

    Raises
    ------
    ValueError
        If conversion was not possible.

    """
    if isinstance(expr, Node):
        return expr
    elif isinstance(expr, Integral):
        return Literal(expr, dtype=uint_type)
    else:
        raise ValueError("Do not know how to convert %r to GEM" % expr)


def extract_type(expressions, klass):
    """Collects objects of type klass in expressions."""
    return tuple(node for node in traversal(expressions) if isinstance(node, klass))


def Piecewise(*args):
    """Represents a piecewise function.

    Parameters
    ----------
    *args
        Each argument is a 2-tuple defining an expression and condition.

    Returns
    -------
    Node
        A nested Conditional.

    """
    expr = None
    pieces = []
    for v, c in args:
        if isinstance(c, (bool, numpy.bool, Literal)) and c:
            expr = as_gem(v)
            break
        pieces.append((as_gem(v), as_gem(c)))
    if expr is None:
        expr = Literal(float("nan"))
    for v, c in reversed(pieces):
        expr = Conditional(c, v, expr)
    return expr
