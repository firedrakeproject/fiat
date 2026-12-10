"""Compact storage for tensors indexed by simplex lattices of `JaggedIndex`."""

from functools import lru_cache

import numpy

from gem.gem import JaggedIndex, jagged_lattice, jagged_layout, lattice_points, uint_type
from gem.cost import iteration_count


def _index_components(indices):
    """Partition indices into connected parent domains."""
    index_set = frozenset(indices)
    neighbours = {index: set() for index in indices}
    for index in indices:
        for parent in index.parents:
            if parent in index_set:
                neighbours[index].add(parent)
                neighbours[parent].add(index)

    components = []
    unseen = set(indices)
    for seed in indices:
        if seed not in unseen:
            continue
        component = {seed}
        pending = [seed]
        unseen.remove(seed)
        while pending:
            for index in neighbours[pending.pop()] & unseen:
                unseen.remove(index)
                component.add(index)
                pending.append(index)
        components.append(tuple(index for index in indices
                                if index in component))
    return tuple(components)


def _is_simplex_lattice(component):
    """Check whether indices describe a nested simplex lattice."""
    return all(
        isinstance(index, JaggedIndex)
        and index.extent == component[0].extent
        and index.parents == component[:position]
        for position, index in enumerate(component))


def compact_index_layout(indices):
    """Compact a product of independent simplex lattices.

    Parameters
    ----------
    indices : tuple of Index
        Indices in loop order.

    Returns
    -------
    shape : tuple of int
        Compact storage shape.
    layout : tuple
        Scalar indices and compact simplex components.

    Notes
    -----
    A simplex lattice is stored along one compact dimension holding just
    its lattice points, in lexicographic order. Rectangular padding is
    exponential in the lattice dimension, so it is avoided whenever the
    lattice is smaller than the box enclosing it.

    """
    shape = []
    layout = []
    for component in _index_components(indices):
        points = _compact_extent(component)
        if points is None:
            shape.extend(index.extent for index in component)
            layout.extend(component)
        else:
            shape.append(points)
            layout.append(component)
    return tuple(shape), tuple(layout)


def _compact_extent(component):
    """Return the compact extent of a simplex lattice, or None to pad.

    A lattice that already fills its box gains nothing from compaction:
    the rank lookup would just be the identity.

    """
    if not _is_simplex_lattice(component):
        return None
    points = len(jagged_lattice(component))
    if points >= iteration_count(component):
        return None
    return points


@lru_cache(maxsize=128)
def _lattice_ranks(layout):
    """Rank of every point of one structural jagged iteration domain."""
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
        Rectangular table of the lexicographic rank of each lattice
        point, indexed by the lattice indices themselves. Entries
        outside the jagged bounds are never read and are set to zero.

    """
    return _lattice_ranks(jagged_layout(component))
