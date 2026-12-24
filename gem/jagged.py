"""Iteration domains and compact storage for jagged indices."""

from functools import lru_cache
from math import comb

import numpy

from gem.gem import Index, JaggedIndex, uint_type
from gem.utils import connected_components


def jagged_layout(multiindex):
    """Return extents and parent positions so equivalent indices share a cache key."""
    positions = {index: i for i, index in enumerate(multiindex)}
    return tuple((index.extent, tuple(positions[p] for p in index.parents)
                  if all(p in positions for p in index.parents) else ())
                 for index in multiindex)


def lattice_mask(layout: tuple[tuple[int, tuple[int, ...]], ...]) -> numpy.ndarray:
    """Mark the admissible index tuples in the enclosing box."""
    shape = tuple(extent for extent, _ in layout)
    grid = numpy.indices(shape, sparse=True)
    mask = True
    for i, (extent, parents) in enumerate(layout):
        if parents:
            mask = mask & (grid[i] + sum(grid[p] for p in parents) < extent)
    return numpy.broadcast_to(mask, shape)


@lru_cache(maxsize=128)
def lattice_points(layout):
    """Return the lattice points in lexicographic order."""
    points = numpy.argwhere(lattice_mask(layout))
    points.flags.writeable = False
    return points


def jagged_lattice(multiindex):
    """Return the admissible index tuples of ``multiindex`` in lexicographic order."""
    return lattice_points(jagged_layout(multiindex))


def index_components(indices):
    """Group indices connected by a chain of parent dependencies."""
    indices = tuple(indices)
    edges = ((index, *index.parents) for index in indices
             if index.parents and all(p in indices for p in index.parents))
    return connected_components(indices, edges)


def simplex_size(component: tuple[Index, ...]) -> int | None:
    r"""Count the points of a complete simplex lattice.

    Parameters
    ----------
    component
        One connected component of the iteration domain, in loop order.

    Returns
    -------
    int or None
        The number of points, :math:`\binom{n+d}{d}`, for a lattice of
        degree :math:`n` in :math:`d` dimensions, or ``None`` for other domains.
    """
    extent = component[0].extent
    if len(component) == 1:
        return extent
    for k, index in enumerate(component):
        if not isinstance(index, JaggedIndex) or index.extent != extent or index.parents != component[:k]:
            return None
    n = extent - 1
    d = len(component)
    return comb(n + d, d)


def compact_index_layout(indices):
    """Determine the storage layout for independent simplex lattices.

    Parameters
    ----------
    indices : tuple of Index
        Indices in loop order.

    Returns
    -------
    shape : tuple of int
        The shape of the temporary after compaction.
    layout : tuple
        One index or tuple of lattice indices per axis of the temporary.

    Notes
    -----
    A single axis stores the points of each complete simplex lattice
    in lexicographic order. For example, a triangular lattice of degree
    two needs six entries in place of a three-by-three array.

    """
    shape = []
    layout = []
    for component in index_components(indices):
        size = simplex_size(component)
        # Keep a single index or a single point without a rank lookup.
        if size is None or len(component) == 1 or size == 1:
            shape.extend(index.extent for index in component)
            layout.extend(component)
        else:
            shape.append(size)
            layout.append(component)
    return tuple(shape), tuple(layout)


@lru_cache(maxsize=128)
def _lattice_ranks(layout):
    """Return the lexicographic rank of each point in the iteration domain."""
    points = lattice_points(layout)
    ranks = numpy.zeros(tuple(extent for extent, _ in layout), dtype=uint_type)
    ranks[tuple(points.T)] = numpy.arange(len(points), dtype=uint_type)
    ranks.flags.writeable = False
    return ranks


def simplex_lattice_ranks(component):
    """Tabulate the compact rank of every point of a simplex lattice.

    Parameters
    ----------
    component : tuple of JaggedIndex
        Nested simplex lattice indices, in loop order.

    Returns
    -------
    numpy.ndarray
        The position of each point in lexicographic order. Entries outside
        the lattice contain zero.

    """
    return _lattice_ranks(jagged_layout(component))
