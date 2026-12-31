# -*- coding: utf-8 -*-
#
# Copyright (C) 2018 Miklós Homolya
#
# This file is part of FIAT (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

import math
import numpy
import scipy.linalg
from itertools import permutations

from FIAT.check_format_variant import parse_lagrange_variant
from FIAT.expansions import ExpansionSet
from FIAT.finite_element import CiarletElement
from FIAT.lagrange import LagrangeDualSet
from FIAT.polynomial_set import PolynomialSet, mis, spanning_basis
from FIAT.reference_element import SimplicialComplex, multiindex_equal, multiindex_successors


class BernsteinExpansionSet(ExpansionSet):
    """Bernstein polynomial expansion set on a simplex."""

    def __init__(self, ref_el):
        if not (ref_el.is_simplex() or ref_el.is_macrocell()):
            raise ValueError("Bernstein expansion sets require a simplex or macrocell")
        super().__init__(ref_el, scale=1.0)

    def get_embedding(self, degree: int, embedded_degree: int) -> list[int]:
        """Reject embedding in this basis."""
        raise NotImplementedError("Bernstein modes require degree elevation")

    def get_xmats(self, degree: int, cell: int = 0, origin: numpy.ndarray | None = None) -> numpy.ndarray:
        """Multiply by each coordinate relative to the origin."""
        dim = self.ref_el.get_spatial_dimension()
        vertices = self.ref_el.get_topology()[dim][cell]
        points = numpy.asarray(self.ref_el.get_vertices_of_subcomplex(vertices))
        if origin is not None:
            points = points - origin
        return numpy.tensordot(points.T, self._get_barycentric_xmats(degree), axes=1)

    def _get_barycentric_xmats(self, degree):
        r"""Multiply by each barycentric coordinate.

        Use :math:`\lambda_i B_\alpha^n = (\alpha_i+1)B_{\alpha+e_i}^{n+1}/(n+1)`.
        """
        dim = self.ref_el.get_spatial_dimension()
        alpha = numpy.array(list(multiindex_equal(dim+1, degree)))
        successors = multiindex_successors(dim+1, degree)
        X = numpy.zeros((dim+1, math.comb(degree+1+dim, dim), len(alpha)))
        for i in range(dim+1):
            X[i, successors[:, i], numpy.arange(len(alpha))] = (alpha[:, i]+1) / (degree+1)
        return X

    def get_dmats(self, degree: int, cell: int = 0, grad_degree: int | None = None) -> numpy.ndarray:
        r"""Differentiate Bernstein modes and elevate the result to ``grad_degree``.

        Use :math:`n\sum_i c_{\alpha+e_i}\nabla\lambda_i` for the coefficient at
        :math:`\alpha` of the gradient in degree :math:`n-1`.

        Parameters
        ----------
        degree : int
            Expansion degree.
        cell : int
            Local simplex index.
        grad_degree : int | None
            Bernstein degree of the gradients. Defaults to ``degree``.

        Returns
        -------
        numpy.ndarray
            Derivative matrices with one column per input mode.
        """
        if grad_degree is None:
            grad_degree = degree
        if grad_degree < max(degree-1, 0):
            raise ValueError(f"The gradient requires degree at least {max(degree-1, 0)}")
        A, _ = self.affine_mappings[cell]
        dim = len(A)
        if degree == 0:
            return numpy.zeros((dim, math.comb(grad_degree+dim, dim), 1))
        gradients = 0.5 * numpy.vstack((-A.sum(axis=0), A))
        successors = multiindex_successors(dim+1, degree-1)
        D = numpy.zeros((dim, len(successors), math.comb(degree+dim, dim)))
        D[:, numpy.arange(len(successors))[:, None], successors] = degree * gradients.T[:, None, :]
        # Elevate the degree. The barycentric coordinates sum to one.
        for n in range(degree-1, grad_degree):
            D = self._get_barycentric_xmats(n).sum(axis=0) @ D
        return D

    def _tabulate_on_cell(self, n, pts, order=0, cell=0, direction=None):
        """Tabulate the expansion set and its derivatives on one cell."""
        if direction is not None:
            raise NotImplementedError("directional Bernstein tabulation is not implemented")

        ref_el = self.ref_el
        dim = ref_el.get_spatial_dimension()
        topology = ref_el.get_topology()
        vertices = ref_el.get_vertices_of_subcomplex(topology[dim][cell])

        B2R = numpy.vstack([numpy.asarray(vertices).T, numpy.ones(len(vertices))])
        R2B = numpy.linalg.inv(B2R)
        points = numpy.asarray(pts)
        B = numpy.concatenate([points, numpy.ones((*points.shape[:-1], 1))],
                              axis=-1).dot(R2B.T)

        raw_result = {
            (derivative, i): vec
            for i, alpha in enumerate(multiindex_equal(dim+1, n))
            for o in range(order + 1)
            for derivative, vec in bernstein_Dx(
                B, alpha, o, R2B
            ).items()
        }
        num_members = math.comb(n + dim, dim)
        dtype = numpy.array(list(raw_result.values())).dtype
        result = {
            alpha: numpy.zeros((num_members, *points.shape[:-1]), dtype=dtype)
            for o in range(order + 1)
            for alpha in mis(dim, o)
        }
        for (alpha, i), vec in raw_result.items():
            result[alpha][i] = vec
        return result


class BernsteinPolynomialSet(PolynomialSet):
    """The Bernstein polynomials of a given degree on a simplex or macrocell.

    :arg ref_el: The simplex or macrocell.
    :arg degree: The polynomial degree.
    :kwarg order: The order of continuity across the interior facets of a
        macrocell, or a dict mapping the dimension (facets or vertices) and
        the entity id to the order of smoothness at that entity. The split
        inherits the parent basis if ``order`` is an integer at least as large
        as ``degree`` and ``entity_ids`` is omitted.
    :kwarg vorder: The order of super-smoothness at the interior vertices of a
        macrocell.  Only allowed when ``order`` is an integer.
    :kwarg entity_ids: An optional entity-to-basis-index map defining the
        ordering of the basis. Each entity carries the basis functions
        associated with the Bernstein coefficients on that entity that lie in
        the minimal determining set.
    :kwarg shape: The value shape.
    """
    def __init__(self, ref_el, degree, order=0, vorder=None, entity_ids=None, shape=()):
        if degree < 0:
            raise ValueError("Bernstein polynomial sets require a nonnegative degree")
        coeffs = _ck_coefficients(ref_el, degree, order, vorder, entity_ids)
        if shape:
            ncomp = math.prod(shape)
            coeffs = numpy.kron(numpy.eye(ncomp), coeffs).reshape(ncomp*len(coeffs), *shape, -1)
        expansion_set = BernsteinExpansionSet(ref_el)
        super().__init__(ref_el, degree, degree, expansion_set, coeffs)


class Bernstein(CiarletElement):
    """A C0 finite element with Bernstein polynomials as basis functions.

    The nodes are linear combinations of Lagrange point evaluations.

    :arg ref_el: The reference simplex.
    :arg degree: The polynomial degree.
    :kwarg variant: A comma-separated string that may specify the type of
        point distribution and the splitting strategy if a macro element is
        desired, as in :class:`FIAT.lagrange.Lagrange`.
        Example: variant='alfeld' gives C0 piecewise Bernstein polynomials
        on the barycentric refinement.
    """

    def __init__(self, ref_el, degree, variant="gll"):
        splitting, point_variant = parse_lagrange_variant(variant)
        if splitting is not None:
            ref_el = splitting(ref_el)
        dual = LagrangeDualSet(ref_el, degree, point_variant=point_variant, sort_entities=True)
        poly_set = BernsteinPolynomialSet(ref_el, degree, entity_ids=dual._macro_entity_ids)
        super().__init__(poly_set, dual, degree, formdegree=0, recombine_dual=True)


class BarycentricMonomialSet:
    r"""A set of barycentric monomials preserved by the simplex symmetries.

    A monomial :math:`\lambda^\alpha = \prod_i \lambda_i^{\alpha_i}` is stored
    as its exponents :math:`\alpha`, one per vertex of the simplex.  The
    symmetries of the simplex permute the barycentric coordinates, so the set
    holds every permutation of the exponents it receives.  The sum of two sets
    holds the monomials of both, and the product of two sets holds the
    products of their monomials.

    :arg exponents: An iterable of exponent tuples.

    :ivar exponents: The frozenset of exponent tuples, closed under permutation.
    """

    def __init__(self, exponents):
        self.exponents = frozenset(perm for alpha in exponents for perm in permutations(alpha))

    @property
    def degree(self):
        """The highest degree of the monomials, which is the embedded superdegree of their span."""
        return max(sum(alpha) for alpha in self.exponents)

    def __add__(self, other):
        return BarycentricMonomialSet(self.exponents | other.exponents)

    def __mul__(self, other):
        products = []
        for alpha in self.exponents:
            for beta in other.exponents:
                products.append(tuple(a + b for a, b in zip(alpha, beta)))
        return BarycentricMonomialSet(products)

    def __pow__(self, n):
        result = self
        for _ in range(n - 1):
            result = result * self
        return result

    def span(self, ref_el):
        """Return the span of the monomials on a simplex or simplicial complex.

        A monomial lives on the entity spanned by the vertices with positive
        exponents.  On a simplicial complex, the monomial takes the barycentric
        coordinates of each cell that contains its entity, and it vanishes on
        the other cells, so the span is continuous.  The basis is
        expanded in the Bernstein polynomials of the highest monomial degree.
        """
        sd = ref_el.get_spatial_dimension()
        num_cells = len(ref_el.get_topology()[sd])
        degree = self.degree
        local_alpha_ids = {alpha: i for i, alpha in enumerate(multiindex_equal(sd + 1, degree))}
        # The positive exponents of a monomial are its exponents on its entity
        betas = {tuple(a for a in alpha if a > 0) for alpha in self.exponents}

        rows = []
        if () in betas:
            # The Bernstein coefficients of constants are all one
            rows.append(numpy.ones((num_cells, len(local_alpha_ids))))
        for m in sorted({sum(beta) for beta in betas}):
            for (dim, entity, beta), local_support in _entity_support_mis(ref_el, m).items():
                if beta not in betas:
                    continue
                # The monomial is a multiple of the Bernstein polynomial B_alpha of
                # degree m, which we raise to the highest degree k as the sum of
                # B_gamma with gamma = alpha + delta, |delta| = k - m.
                # Scale B_alpha to unit mean square on its supporting cells.
                scale = math.sqrt(
                    math.comb(2*m, m) * math.comb(2*m + sd, sd)
                    / math.prod(math.comb(2*a, a) for a in beta)
                )
                row = numpy.zeros((num_cells, len(local_alpha_ids)))
                for cell, alpha in local_support:
                    for delta in multiindex_equal(sd + 1, degree - m):
                        gamma = tuple(a + d for a, d in zip(alpha, delta))
                        binomials = math.prod(math.comb(g, a) for g, a in zip(gamma, alpha))
                        row[cell, local_alpha_ids[gamma]] = scale * (binomials / math.comb(degree, m))
                rows.append(row)

        rows = numpy.array(rows).reshape(len(rows), -1)
        coeffs = spanning_basis(rows, rtol=numpy.finfo(rows.dtype).eps * max(rows.shape))
        return PolynomialSet(ref_el, degree, degree, BernsteinExpansionSet(ref_el), coeffs)


def polynomials(sd, degree):
    """Return the barycentric monomials spanning the polynomials of a given degree.

    A negative degree gives an empty set of monomials.
    """
    return BarycentricMonomialSet(multiindex_equal(sd + 1, degree))


def bubble(sd, dim):
    """Return the bubbles of the entities of a given dimension.

    The bubble of an entity is the product of the barycentric coordinates of
    its vertices.
    """
    return BarycentricMonomialSet([(1,) * (dim + 1) + (0,) * (sd - dim)])


def bernstein_transfer_matrix(ref_el: SimplicialComplex, degree: int, target_verts: tuple, cell: int = 0) -> numpy.ndarray:
    """Return the matrix that maps Bernstein coefficients from one simplex to another.

    If the target is a subcell, this restricts the polynomial to that subcell.
    If the simplices share a facet, this extends the polynomial across the facet.

    Parameters
    ----------
    ref_el : SimplicialComplex
        Simplex or macrocell of dimension :math:`d`.
    degree : int
        Polynomial degree.
    target_verts : tuple
        Cartesian coordinates of the target vertices in local vertex order.
    cell : int
        Index of the source simplex in ``ref_el``.

    Returns
    -------
    numpy.ndarray
        T such that ``target_coeffs = T @ source_coeffs``, both ordered as
        ``multiindex_equal(d + 1, degree)``.
    """
    sd = ref_el.get_spatial_dimension()
    target_verts = numpy.asarray(target_verts)
    if degree < 0 or target_verts.shape != (sd + 1, sd):
        raise ValueError(f"Expected a nonnegative degree and {sd + 1} vertices of dimension {sd}")
    source_vertex_ids = ref_el.get_topology()[sd][cell]
    source_verts = ref_el.get_vertices_of_subcomplex(source_vertex_ids)
    # Keep the barycentric coordinates of shared vertices exact.
    bary = (target_verts[:, None, :] == source_verts).all(axis=2).astype(float)
    new_vertex_mask = ~bary.any(axis=1)
    if new_vertex_mask.any():
        bary[new_vertex_mask] = ref_el.compute_barycentric_coordinates(target_verts[new_vertex_mask], entity=(sd, cell))

    # Row beta + e_i follows from row beta by one step of de Casteljau's
    # algorithm at target vertex i.
    T = numpy.ones((1, 1))
    for n in range(1, degree + 1):
        successors = multiindex_successors(sd + 1, n - 1)
        rows = numpy.arange(len(successors))[:, None]
        T_lower = T
        T = numpy.empty((math.comb(n + sd, sd), math.comb(n + sd, sd)))
        for i in range(sd + 1):
            step = numpy.zeros((len(successors), len(T)))
            step[rows, successors] = bary[i]
            T[successors[:, i]] = T_lower @ step
    return T


def bernstein_db(points, ks, alpha=None):
    """Evaluates Bernstein polynomials or its derivative at barycentric
    points.

    :arg points: array of points in barycentric coordinates
    :arg ks: exponents defining the Bernstein polynomial
    :arg alpha: derivative tuple

    :returns: array of Bernstein polynomial values at given points.
    """
    points = numpy.asarray(points)
    ks = numpy.array(tuple(ks))

    *shp, d_1 = points.shape
    assert d_1 == len(ks)

    if alpha is None:
        alpha = numpy.zeros(d_1, dtype=int)
    else:
        alpha = numpy.array(tuple(alpha))
        assert d_1 == len(alpha)

    ls = ks - alpha
    if any(k < 0 for k in ls):
        return numpy.zeros(len(points))
    elif all(k == 0 for k in ls):
        return numpy.ones(len(points))
    else:
        # Calculate coefficient
        coeff = math.factorial(ks.sum())
        for k in ls:
            coeff //= math.factorial(k)
        return coeff * numpy.prod(points**ls, axis=-1)


def bernstein_Dx(points, ks, order, R2B):
    """Evaluates Bernstein polynomials or its derivatives according to
    reference coordinates.

    :arg points: array of points in BARYCENTRIC COORDINATES
    :arg ks: exponents defining the Bernstein polynomial
    :arg alpha: derivative order (returns all derivatives of this
                specified order)
    :arg R2B: linear mapping from reference to barycentric coordinates

    :returns: dictionary mapping from derivative tuples to arrays of
              Bernstein polynomial values at given points.
    """
    points = numpy.asarray(points)
    ks = tuple(ks)

    *shp, d_1 = points.shape
    assert d_1 == len(ks)

    # Collect derivatives according to barycentric coordinates
    Db_map = {alpha: bernstein_db(points, ks, alpha)
              for alpha in mis(d_1, order)}

    # Arrange derivative tensor (barycentric coordinates)
    dtype = numpy.array(list(Db_map.values())).dtype
    Db_shape = (d_1,) * order
    Db_tensor = numpy.empty(Db_shape + tuple(shp), dtype=dtype)
    for ds in numpy.ndindex(Db_shape):
        alpha = tuple(map(ds.count, range(d_1)))
        Db_tensor[ds] = Db_map[alpha]

    # Coordinate transformation: barycentric -> reference
    result = {}
    for alpha in mis(d_1 - 1, order):
        values = Db_tensor
        for d, k in enumerate(alpha):
            for _ in range(k):
                values = R2B[:, d].dot(values)
        result[alpha] = values
    return result


def _entity_support_mis(ref_el, degree):
    """Collect the local Bernstein multiindices supporting each C0 function.

    :returns: A dict mapping the C0 Bernstein function associated with an
        entity and restricted multiindex, keyed as ``(entity_dim, entity_id,
        beta)``, to the list of ``(cell_id, alpha)`` pairs locating its local
        Bernstein multiindices.
    """
    topology = ref_el.get_topology()
    sd = ref_el.get_spatial_dimension()
    connectivity = ref_el.get_connectivity()

    betas = {dim: tuple(multiindex_equal(dim + 1, degree, imin=1))
             for dim in topology}
    entity_support_mis = {}
    for cell, cell_vertices in topology[sd].items():
        for entity_dim, entities in topology.items():
            for entity_id in connectivity[(sd, entity_dim)][cell]:
                entity_vertices = entities[entity_id]
                for beta in betas[entity_dim]:
                    # A C0 Bernstein function is identified by its entity and
                    # its Bernstein multiindex on that entity.  Record every
                    # cell-local multiindex that contributes to that function.
                    alpha = [0] * (sd + 1)
                    for vertex, exponent in zip(entity_vertices, beta):
                        alpha[cell_vertices.index(vertex)] = exponent
                    entity_support = (entity_dim, entity_id, beta)
                    entity_support_mis.setdefault(entity_support, []).append(
                        (cell, tuple(alpha)))
    return entity_support_mis


def _ordered_columns(ref_el, degree, columns, entity_ids=None):
    """Return the C0 coefficient indices in the requested basis order.

    ``columns`` maps each entity key from ``_entity_support_mis`` to a global
    C0 coefficient index. It contains all indices for a C0 basis and only
    the minimal determining set for a smoother basis. If ``entity_ids`` is
    given, its numbering determines the order of the basis functions.
    """
    if entity_ids is None:
        # Group multiindices that differ only by a permutation.
        ordered = sorted(columns, key=lambda support: sorted(support[2], reverse=True))
        return [columns[support] for support in ordered]

    basis_ids = {}
    for dim, entities in ref_el.get_topology().items():
        betas = list(multiindex_equal(dim + 1, degree, imin=1))
        for entity in entities:
            entity_columns = [columns[dim, entity, beta] for beta in betas if (dim, entity, beta) in columns]
            ids = entity_ids[dim][entity]
            if len(ids) != len(entity_columns):
                raise ValueError(f"Expected {len(entity_columns)} basis functions on entity "
                                 f"{(dim, entity)}, but got {len(ids)}")
            basis_ids.update(zip(entity_columns, ids))
    return sorted(basis_ids, key=basis_ids.get)


def _independent_columns(A, classes, tol=1e-8):
    """Select a column basis of ``A``, one priority class at a time.

    :arg A: The matrix.
    :arg classes: A list of lists of column indices, in decreasing priority.
    :kwarg tol: The relative residual below which a column is considered to
        be in the span of the columns already selected.
    :returns: The indices of the selected columns.

    Within each class, the column with the largest residual relative to its
    norm is selected first (column pivoting), so that the selected columns are
    well conditioned.  The class is exhausted when every remaining column lies
    in the span of the columns selected so far.
    """
    norms = numpy.linalg.norm(A, axis=0)
    R = A.astype(float).copy()
    selected = []
    for columns in classes:
        columns = [j for j in columns if norms[j] > 0]
        while columns:
            ratios = numpy.linalg.norm(R[:, columns], axis=0) / norms[columns]
            k = numpy.argmax(ratios)
            if ratios[k] <= tol:
                break
            j = columns.pop(k)
            q = R[:, j] / numpy.linalg.norm(R[:, j])
            # Two passes of Gram-Schmidt keep the residuals orthogonal.
            for _ in range(2):
                R -= numpy.outer(q, q @ R)
            selected.append(j)
    return selected


def _ck_coefficients(ref_el, degree, order, vorder, entity_ids=None):
    """Construct smooth Bernstein coefficients from a minimal determining set.

    The spline space consists of C0 piecewise polynomials with the requested
    smoothness on the specified facets and vertices.  The smoothness relations
    on the C0 Bernstein coefficients form a matrix ``A``, whose null space is
    the spline space.  A minimal determining set (MDS) is selected from that
    null space, and the remaining coefficients are solved for.

    :returns: An array with one row per spline basis function. Each row
        concatenates its local Bernstein coefficients in cell order.
    """
    sd = ref_el.get_spatial_dimension()
    topology = ref_el.get_topology()
    if degree == 0:
        return numpy.ones((1, len(topology[sd])))

    interior_facets = ref_el.get_interior_facets(sd - 1)
    if not isinstance(order, dict):
        # If order >= degree, the splines are the polynomials on the parent simplex.
        parent = ref_el.get_parent()
        if order >= degree and entity_ids is None and interior_facets and parent is not None:
            transfer = [bernstein_transfer_matrix(parent, degree, ref_el.get_vertices_of_subcomplex(vertex_ids))
                        for vertex_ids in topology[sd].values()]
            return BernsteinPolynomialSet(parent, degree).get_coeffs() @ numpy.vstack(transfer).T

        # Assign the smoothness orders to the interior facets and vertices.
        vorder = order if vorder is None else max(order, vorder)
        order = {
            sd - 1: dict.fromkeys(interior_facets, order),
            0: dict.fromkeys(ref_el.get_interior_facets(0), vorder),
        }
    elif vorder is not None:
        raise ValueError("vorder cannot be specified with entity-specific orders")

    for dim, entities in order.items():
        if dim not in {0, sd - 1}:
            raise NotImplementedError("Only facet and vertex constraints have been implemented")
        if not set(entities).issubset(topology[dim]):
            raise ValueError(f"Unknown entities of dimension {dim} in the smoothness orders")
    facet_orders = order.get(sd - 1, {})
    vertex_orders = order.get(0, {})
    if any(r > 0 and f not in interior_facets for f, r in facet_orders.items()):
        raise ValueError("Positive facet orders require interior facets")

    # Map each cell-local Bernstein coefficient to its global C0 function.
    entity_support_mis = _entity_support_mis(ref_el, degree)
    supports = list(entity_support_mis)
    indices = {alpha: i for i, alpha in enumerate(multiindex_equal(sd + 1, degree))}
    local_to_global = numpy.empty((len(topology[sd]), len(indices)), dtype=int)
    for j, locations in enumerate(entity_support_mis.values()):
        for cell, alpha in locations:
            local_to_global[cell, indices[alpha]] = j

    # Equate the coefficients on one side of each facet with those transferred
    # from the other side. Let m be the exponent of the vertex opposite the
    # facet. C^r across the facet matches the layers 1 <= m <= r, and C^rho at
    # a vertex v matches the disk D_rho(v) (Lai and Schumaker, Lemma 5.10).
    # The C0 basis already matches the layer m = 0.
    alphas = numpy.array(list(indices))
    relations = []
    for facet in interior_facets:
        source_cell, target_cell = ref_el.connectivity[(sd - 1, sd)][facet]
        target_vertex_ids = topology[sd][target_cell]
        facet_vertex_ids = topology[sd - 1][facet]
        beta = alphas[:, [target_vertex_ids.index(v) for v in facet_vertex_ids]]
        m = degree - beta.sum(axis=1)
        rho = [vertex_orders.get(v, 0) for v in facet_vertex_ids]
        in_layers = m <= facet_orders.get(facet, 0)
        in_disks = (degree - beta <= rho).any(axis=1)
        rows = numpy.flatnonzero((m > 0) & (in_layers | in_disks))
        if len(rows):
            # The row order breaks ties in the choice of the determining set.
            rows = rows[numpy.lexsort((*beta[rows].T[::-1], m[rows]))]
            target_verts = ref_el.get_vertices_of_subcomplex(target_vertex_ids)
            transfer = bernstein_transfer_matrix(ref_el, degree, target_verts, source_cell)
            block = numpy.zeros((len(rows), len(supports)))
            block[:, local_to_global[source_cell]] -= transfer[rows]
            block[numpy.arange(len(rows)), local_to_global[target_cell, rows]] += 1
            relations.append(block)

    if not relations:
        columns = {support: j for j, support in enumerate(supports)}
        ordered = _ordered_columns(ref_el, degree, columns, entity_ids)
        return numpy.eye(len(supports))[ordered][:, local_to_global.ravel()]

    A = numpy.vstack(relations)
    A /= abs(A).max(axis=1, keepdims=True)

    # The smooth splines are the null space of A.  A set M of coefficients is
    # determining if and only if the null space basis N restricted to M is
    # invertible (Lai and Schumaker, Section 5.6).  Select M by column
    # pivoting on N.T so that the dependent coefficients, N[D] @ inv(N[M]),
    # stay bounded.  Boundary coefficients are selected first, and then
    # interior coefficients from the highest to the lowest entity dimension.
    _, sigma, Vt = numpy.linalg.svd(A)
    rank = numpy.count_nonzero(sigma > 1e-10 * sigma[0])
    interior_entities = {dim: set(ref_el.get_interior_facets(dim)) for dim in topology}
    classes = {}
    for j, (dim, entity, _) in enumerate(supports):
        classes.setdefault((entity not in interior_entities[dim], dim), []).append(j)
    free = _independent_columns(Vt[rank:], [classes[c] for c in sorted(classes, reverse=True)])
    if len(free) != len(supports) - rank:
        raise ValueError("Smoothness constraints do not determine all coefficients")

    free = _ordered_columns(ref_el, degree, {supports[j]: j for j in free}, entity_ids)
    dependent = numpy.setdiff1d(numpy.arange(len(supports)), free)

    # Solve the smoothness relations for the dependent coefficients.
    A_free, A_dependent = A[:, free], A[:, dependent]
    X, *_ = scipy.linalg.lstsq(A_dependent, -A_free, lapack_driver="gelsy")
    if not numpy.allclose(A_free + A_dependent @ X, 0, atol=1e-10):
        raise ValueError("Smoothness constraints are inconsistent with the determining set")
    coeffs = numpy.empty((len(free), len(supports)))
    coeffs[:, free] = numpy.eye(len(free))
    coeffs[:, dependent] = X.T
    # The Bernstein coefficients of constants are all one, so the basis
    # functions sum to one exactly.
    coeffs[-1] = 1 - coeffs[:-1].sum(axis=0)
    return coeffs[:, local_to_global.ravel()]
