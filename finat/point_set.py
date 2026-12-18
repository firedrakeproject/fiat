import abc
import hashlib
from functools import cached_property
from itertools import chain, product
from math import prod

import numpy

from FIAT.macro import bary_to_xy
from FIAT.precision import calibrate_tolerance
from finat.physically_mapped import literal_array, sparse_vecmat

import gem
from gem.utils import safe_repr


class AbstractPointSet(abc.ABC):
    """A way of specifying a known set of points, perhaps with some
    (tensor) structure.

    Points, when stored, have shape point_set_shape + (point_dimension,)
    where point_set_shape is () for scalar, (N,) for N element vector,
    (N, M) for N x M matrix etc.
    """
    def __hash__(self):
        return int.from_bytes(hashlib.md5(repr(self).encode()).digest(), byteorder="big")

    @abc.abstractmethod
    def __repr__(self):
        pass

    @property
    @abc.abstractmethod
    def points(self):
        """A flattened numpy array of points or :class:`UnknownPointsArray`
        object with shape (# of points, point dimension)."""

    @property
    def dimension(self):
        """Point dimension."""
        return self.points.shape[-1]

    @property
    @abc.abstractmethod
    def indices(self):
        """GEM indices with matching shape and extent to the structure of the
        point set."""

    @property
    @abc.abstractmethod
    def expression(self):
        """GEM expression describing the points, with free indices
        ``self.indices`` and shape (point dimension,)."""

    def almost_equal(self, other, tolerance=None):
        """Approximate numerical equality of point sets."""
        if type(self) is not type(other) or self.points.shape != other.points.shape:
            return False
        if tolerance is None:
            tolerance = calibrate_tolerance(1e-12, self.points.dtype)
        return numpy.allclose(self.points, other.points, rtol=0, atol=tolerance)

    @cached_property
    def point_sets(self):
        """The point sets this point set is a union of.

        A plain point set is the union of just itself; overridden by
        :class:`UnionPointSet` for the point sets it is actually a union of.
        """
        return (self,)


class PointSingleton(AbstractPointSet):
    """A point set representing a single point.

    These have a ``gem.Literal`` expression and no indices."""

    def __init__(self, point):
        """Build a PointSingleton from a single point.

        :arg point: A single point of shape (D,) where D is the dimension of
            the point."""
        point = numpy.asarray(point)
        # 1 point ought to be a 1D array - see docstring above and points method
        assert len(point.shape) == 1
        self.point = point

    def __repr__(self):
        return f"{type(self).__name__}({safe_repr(self.point)})"

    @cached_property
    def points(self):
        # Make sure we conform to the expected (# of points, point dimension)
        # shape
        return self.point.reshape(1, -1)

    indices = ()

    @cached_property
    def expression(self):
        return gem.as_gem(self.point)


class UnknownPointsArray():
    """A placeholder for a set of unknown points with appropriate length
    and size but without indexable values. For use with an
    :class:`AbstractPointSet` whose points are not known at compile
    time."""
    def __init__(self, shape):
        """
        :arg shape: The shape of the unknown set of N points of shape
            (N, D) where D is the dimension of each point.
        """
        assert len(shape) == 2
        self.shape = shape

    def __len__(self):
        return self.shape[0]


class UnknownPointSet(AbstractPointSet):
    """A point set representing a vector of points with unknown
    locations but known :class:`gem.gem.Variable` expression.

    The ``.points`` property is an :class:`UnknownPointsArray` object with
    shape (N, D) where N is the number of points and D is their
    dimension.

    The ``.expression`` property is a derived :func:`gem.gem.partial_indexed` with
    shape (D,) and free indices for the points N."""

    def __init__(self, points_expr):
        r"""Build a PointSingleton from a gem expression for a single point.

        :arg points_expr: A ``gem.Variable`` expression representing a
            vector of N points in D dimensions. Should have shape (N, D)
            and no free indices. For runtime tabulation the variable
            name should begin with \'rt_:\'."""
        assert isinstance(points_expr, gem.Variable)
        assert points_expr.free_indices == ()
        assert len(points_expr.shape) == 2
        self._points_expr = points_expr

    def __repr__(self):
        return f"{type(self).__name__}({self._points_expr!r})"

    @cached_property
    def points(self):
        return UnknownPointsArray(self._points_expr.shape)

    @cached_property
    def indices(self):
        return tuple(gem.Index(extent=N) for N in self._points_expr.shape[:-1])

    @cached_property
    def expression(self):
        return gem.partial_indexed(self._points_expr, self.indices)


class PointSet(AbstractPointSet):
    """A basic point set with no internal structure representing a vector of
    points."""

    def __init__(self, points):
        """Build a PointSet from a vector of points

        :arg points: A vector of N points of shape (N, D) where D is the
            dimension of each point."""
        points = numpy.asarray(points)
        assert len(points.shape) == 2
        self.points = points

    def __repr__(self):
        return f"{type(self).__name__}({self.points!r})"

    @cached_property
    def points(self):
        pass  # set at initialisation

    @cached_property
    def indices(self):
        return tuple(gem.Index(extent=N) for N in self.points.shape[:-1])

    @cached_property
    def expression(self):
        return gem.partial_indexed(gem.Literal(self.points), self.indices)


class GaussLegendrePointSet(PointSet):
    """Gauss-Legendre quadrature points on the interval.

    This facilitates implementing discontinuous spectral elements.
    """
    def __init__(self, points):
        super().__init__(points)
        assert self.points.shape[1] == 1


class GaussLobattoLegendrePointSet(PointSet):
    """Gauss-Lobatto-Legendre quadrature points on the interval.

    This facilitates implementing continuous spectral elements.
    """
    def __init__(self, points):
        super().__init__(points)
        assert self.points.shape[1] == 1


class KMVPointSet(PointSet):
    """KMV quadrature points on the simplex.

    This facilitates implementing continuous spectral elements.
    """
    def __init__(self, points):
        super().__init__(points)


class _ProductPointSet(AbstractPointSet):
    """Point sets with one independent group of indices per factor."""

    def __init__(self, factors):
        self.factors = tuple(factors)
        # Each factor contributes the GEM indices of its points.  A factor
        # that occurs twice would make both occurrences share one index.
        if len(set(self.indices)) < len(self.indices):
            raise ValueError("Factors of a product point set must not share point indices: "
                             "pass a separate point set for each factor")

    def __repr__(self):
        return f"{type(self).__name__}({self.factors!r})"

    @cached_property
    def indices(self):
        return tuple(chain.from_iterable(ps.indices for ps in self.factors))

    def almost_equal(self, other, tolerance=None):
        """Approximate numerical equality of point sets."""
        return (type(self) is type(other) and len(self.factors) == len(other.factors)
                and all(s.almost_equal(o, tolerance=tolerance)
                        for s, o in zip(self.factors, other.factors)))


class TensorPointSet(_ProductPointSet):

    @cached_property
    def points(self):
        return numpy.array([list(chain(*pt_tuple))
                            for pt_tuple in product(*[ps.points
                                                      for ps in self.factors])])

    @cached_property
    def expression(self):
        result = []
        for point_set in self.factors:
            for i in range(point_set.dimension):
                result.append(gem.Indexed(point_set.expression, (i,)))
        return gem.ListTensor(result)


def _barycentric_coordinates(eta):
    """Return the barycentric coordinates of the collapsed point."""
    return tuple(t * prod(1 - u for u in eta[k:]) for k, t in enumerate((1, *eta)))


class CollapsedTensorProductPointSet(_ProductPointSet):
    r"""A tensor product of points on the interval mapped to the simplex by collapsed coordinates.

    The factors are one-dimensional point sets on the ``[0, 1]`` reference
    interval.  Map their tensor product to the simplex with vertices
    :math:`v_0, \ldots, v_d` by

    .. math:: x = \sum_{i=0}^d \lambda_i v_i, \qquad
              \lambda_0 = \prod_u (1 - \eta_u), \qquad
              \lambda_{t+1} = \eta_t \prod_{u>t}(1 - \eta_u).

    Unlike a :class:`TensorPointSet`, the factors do not give the Cartesian
    coordinates of the points.

    Parameters
    ----------
    factors : tuple of AbstractPointSet
        One-dimensional point sets of collapsed coordinates, one per
        spatial dimension of the simplex.
    ref_el : FIAT.reference_element.Simplex, optional
        Target simplex. Defaults to the unit simplex.

    Raises
    ------
    ValueError
        If the factors do not give one interval per dimension of the simplex.
    """

    def __init__(self, factors, ref_el=None):
        super().__init__(factors)
        if not self.factors:
            raise ValueError("Collapsed point sets need at least one factor")
        if any(ps.dimension != 1 for ps in self.factors):
            raise ValueError("Collapsed point sets need one-dimensional factors")
        if ref_el is None:
            self.vertices = numpy.eye(self.dimension + 1)[:, 1:]
        elif ref_el.is_simplex() and ref_el.get_spatial_dimension() == self.dimension:
            self.vertices = numpy.asarray(ref_el.vertices)
        else:
            raise ValueError("Expected one collapsed coordinate per dimension of a simplex")

    def __repr__(self):
        return f"{type(self).__name__}({self.factors!r}, {safe_repr(self.vertices)})"

    def almost_equal(self, other, tolerance=None):
        return (super().almost_equal(other, tolerance=tolerance)
                and numpy.array_equal(self.vertices, other.vertices))

    @property
    def dimension(self):
        return len(self.factors)

    @cached_property
    def points(self):
        eta = [ps.points.ravel() for ps in self.factors]
        grids = numpy.meshgrid(*eta, indexing="ij")
        bary = numpy.stack(_barycentric_coordinates(grids), axis=-1)
        return bary_to_xy(self.vertices, bary.reshape(-1, self.dimension + 1))

    @cached_property
    def expression(self):
        eta = [gem.Indexed(ps.expression, (0,)) for ps in self.factors]
        return gem.ListTensor(sparse_vecmat(_barycentric_coordinates(eta), literal_array(self.vertices)))


class UnionPointSet(PointSet):
    """All of the points of several point sets, along a single point index.

    :arg point_sets: the point sets to take the union of, in the order they
        occupy the point index.  A union of unions is flattened.

    These are the points of a dual basis that evaluates summand by summand,
    named so that a function space can be built on them.  The point sets are
    kept because an element that needs their structure to tabulate -- a tensor
    product, which cannot factor the union -- tabulates on each in turn.
    """

    def __init__(self, point_sets):
        self.point_sets = tuple(chain(*(ps.point_sets for ps in point_sets)))
        super().__init__(numpy.concatenate([ps.points
                                            for ps in self.point_sets]))

    def __repr__(self):
        return f"{type(self).__name__}({self.point_sets!r})"


class FacetPointSet(AbstractPointSet):
    """A point set on facets.

    A FacetPointSet is constructed by mapping a lower-dimensional PointSet
    onto all facets of a higher-dimensional cell.

    Parameters
    ----------
    cell : FIAT.Cell
        The cell.
    ps : PointSet
        A lower-dimensional point set.

    """
    def __init__(self, cell, ps):
        self.cell = cell
        self.ps = ps

    def __repr__(self):
        return f"{type(self).__name__}({self.ps!r})"

    @cached_property
    def entities(self):
        """The list of all cell entites matching the reference point set dimension."""
        to_int = lambda x: sum(x) if isinstance(x, tuple) else x
        top = self.cell.topology
        return [(dim, entity)
                for dim in sorted(top)
                for entity in sorted(top[dim])
                if to_int(dim) == self.ps.dimension]

    @cached_property
    def points(self):
        """The array with the reference points mapped onto each facet."""
        ref_pts = self.ps.points
        pts = [self.cell.get_entity_transform(dim, entity)(ref_pts)
               for dim, entity in self.entities]
        return numpy.concatenate(pts)

    @cached_property
    def indices(self):
        """An Index tuple of the facet index and the reference point indices."""
        return (gem.Index(extent=len(self.entities)), *self.ps.indices)

    @cached_property
    def expression(self):
        shape = tuple(i.extent for i in self.indices) + (self.dimension,)
        return gem.partial_indexed(gem.Literal(self.points.reshape(shape)), self.indices)

    def almost_equal(self, other, tolerance=None):
        """Approximate numerical equality of point sets"""
        return type(self) is type(other) and \
            self.cell == other.cell and \
            self.ps.almost_equal(other.ps, tolerance=tolerance)
