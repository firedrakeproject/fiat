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
from itertools import permutations, product

from FIAT.check_format_variant import parse_lagrange_variant
from FIAT.expansions import ExpansionSet
from FIAT.finite_element import CiarletElement
from FIAT.lagrange import LagrangeDualSet
from FIAT.polynomial_set import PolynomialSet, mis, spanning_basis
from FIAT.reference_element import SimplicialComplex, multiindex_equal


class BernsteinExpansionSet(ExpansionSet):
    """Bernstein polynomial expansion set on a simplex."""

    def __init__(self, ref_el):
        if not (ref_el.is_simplex() or ref_el.is_macrocell()):
            raise ValueError("Bernstein expansion sets require a simplex or macrocell")
        super().__init__(ref_el, scale=1.0)

    def get_embedding(self, degree: int, embedded_degree: int) -> list[int]:
        """Reject embedding in this basis."""
        raise NotImplementedError("Bernstein modes require degree elevation")

    def _indices(self, degree: int) -> numpy.ndarray:
        r"""Return the indices of :math:`\alpha + e_i` for :math:`|\alpha| = n`."""
        dim = self.ref_el.get_spatial_dimension()
        indices = {alpha: i for i, alpha in enumerate(multiindex_equal(dim+1, degree+1))}
        return numpy.array([[indices[alpha[:i] + (a+1,) + alpha[i+1:]] for i, a in enumerate(alpha)]
                            for alpha in multiindex_equal(dim+1, degree)])

    def get_xmats(self, degree: int, cell: int = 0, origin: numpy.ndarray | None = None) -> numpy.ndarray:
        r"""Multiply by each coordinate relative to the origin.

        Use :math:`\lambda_i B_\alpha^n = (\alpha_i+1)B_{\alpha+e_i}^{n+1}/(n+1)`.
        """
        dim = self.ref_el.get_spatial_dimension()
        vertices = self.ref_el.get_topology()[dim][cell]
        points = numpy.asarray(self.ref_el.get_vertices_of_subcomplex(vertices))
        if origin is not None:
            points = points - origin
        alpha = numpy.array(list(multiindex_equal(dim+1, degree)))
        X = numpy.zeros((dim, math.comb(degree+1+dim, dim), len(alpha)))
        X[:, self._indices(degree), numpy.arange(len(alpha))[:, None]] = points.T[:, None, :] * (alpha+1) / (degree+1)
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
        indices = self._indices(degree-1)
        rows = numpy.arange(len(indices))[:, None]
        D = numpy.zeros((dim, len(indices), math.comb(degree+dim, dim)))
        D[:, rows, indices] = degree * gradients.T[:, None, :]
        for n in range(degree, grad_degree+1):
            alpha = numpy.array(list(multiindex_equal(dim+1, n-1)))
            E = numpy.zeros((math.comb(n+dim, dim), len(alpha)))
            E[self._indices(n-1), numpy.arange(len(alpha))[:, None]] = (alpha+1) / n
            D = E @ D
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

    Each column gives the coefficients of one source basis function in the
    target basis. If the target is a subcell, this restricts the polynomial
    to that subcell. If the simplices share a facet, the same matrix extends
    the source polynomial across the facet into the neighbouring cell.

    To compute the target coefficient with multiindex ``beta``, apply
    ``beta[i]`` steps of de Casteljau's algorithm at each target vertex
    ``i``. For ``m`` steps, the weights are the values of the source
    Bernstein polynomials of degree ``m`` at that vertex.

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
        Matrix ``T`` such that ``target_coeffs = T @ source_coeffs`` for the same
        polynomial. Both vectors follow ``multiindex_equal(d + 1, degree)``.
        The exponents in each multiindex follow the local vertex order.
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

    # Store only the nonzero weights for each vertex and number of steps.
    weights = {}
    for m in range(degree + 1):
        for gamma in multiindex_equal(sd + 1, m):
            for i, value in enumerate(bernstein_db(bary, gamma)):
                if value:
                    weights.setdefault((i, m), []).append((gamma, value))

    indices = {alpha: j for j, alpha in enumerate(multiindex_equal(sd + 1, degree))}
    T = numpy.zeros((len(indices), len(indices)))
    for beta, row in indices.items():
        vertex_weights = [weights[i, m] for i, m in enumerate(beta)]
        for terms in product(*vertex_weights):
            exponents, values = zip(*terms)
            alpha = tuple(map(sum, zip(*exponents)))
            T[row, indices[alpha]] += math.prod(values)
    return T


def bernstein_db(points, ks, alpha=None):
    """Evaluate a Bernstein polynomial or its derivative in barycentric coordinates.

    :arg points: Points in barycentric coordinates.
    :arg ks: Exponents of the Bernstein polynomial.
    :arg alpha: Multiindex of the derivative.
    :returns: The values of the polynomial at the given points, or the
        values of its derivative if ``alpha`` is supplied.
    """
    points = numpy.asarray(points)
    ks = numpy.array(tuple(ks))

    alpha = (0,) * len(ks) if alpha is None else tuple(alpha)
    assert points.shape[-1] == len(ks) == len(alpha)

    exponents = ks - alpha
    if any(k < 0 for k in exponents):
        return numpy.zeros(len(points))
    elif all(k == 0 for k in exponents):
        return numpy.ones(len(points))
    else:
        coeff = math.factorial(ks.sum()) // math.prod(math.factorial(k) for k in exponents)
        return coeff * numpy.prod(points**exponents, axis=-1)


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
    """Map each C0 Bernstein function to its local multiindices.

    The cells that share an entity must agree on the Bernstein coefficients
    of the trace on that entity. Each such coefficient therefore belongs to
    one global C0 basis function.

    :returns: A dict mapping ``(entity_dim, entity_id, beta)`` to the list of
        ``(cell, alpha)`` pairs for all cells containing the entity. Here
        ``beta`` is the multiindex on the entity and ``alpha`` is its extension
        to the cell in local vertex order.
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
                    # Extend the entity multiindex by zero at the other vertices.
                    exponents = dict(zip(entity_vertices, beta))
                    alpha = tuple(exponents.get(v, 0) for v in cell_vertices)
                    entity_support = (entity_dim, entity_id, beta)
                    entity_support_mis.setdefault(entity_support, []).append((cell, alpha))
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
    """Return the Bernstein coefficients of a spline basis with the requested smoothness.

    Start with C0 piecewise polynomials. The smoothness conditions at the
    specified facets and vertices form a matrix ``A`` acting on the global
    C0 coefficients. Its null space is the spline space.

    Across an interior facet, transfer the source polynomial to the
    neighbouring cell. The exponent ``m`` of the vertex opposite the facet
    gives the normal layer of a coefficient in that cell. The C0 basis
    already matches the traces at ``m = 0``. Continuity of order ``r`` requires
    the transferred and local coefficients to agree for ``1 <= m <= r``.

    A minimal determining set consists of independent C0 coefficients
    whose values uniquely determine the spline. To construct each basis
    function, set one of these coefficients to one and the others to zero.
    Solve the smoothness equations for the remaining coefficients.

    For scalar ``order >= degree``, adjacent polynomials agree everywhere.
    If ``entity_ids`` is omitted, transfer the parent basis directly to the
    subcells of the split.

    :returns: An array with one row per spline basis function. Each row
        concatenates its local Bernstein coefficients in cell order.
    """
    sd = ref_el.get_spatial_dimension()
    topology = ref_el.get_topology()
    if degree == 0:
        return numpy.ones((1, len(topology[sd])))

    interior_facets = ref_el.get_interior_facets(sd - 1)
    if not isinstance(order, dict):
        # Restrict each polynomial on the parent simplex to the subcells.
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
    if any(r > 0 and f not in interior_facets for f, r in order.get(sd - 1, {}).items()):
        raise ValueError("Positive facet orders require interior facets")

    # Map each cell-local Bernstein coefficient to its global C0 function.
    entity_support_mis = _entity_support_mis(ref_el, degree)
    supports = list(entity_support_mis)
    indices = {alpha: i for i, alpha in enumerate(multiindex_equal(sd + 1, degree))}
    local_to_global = numpy.empty((len(topology[sd]), len(indices)), dtype=int)
    for j, locations in enumerate(entity_support_mis.values()):
        for cell, alpha in locations:
            local_to_global[cell, indices[alpha]] = j

    # Match the first r normal layers across each facet and the disks
    # D_rho(v) at its vertices (Lai and Schumaker, Lemma 5.10).
    alphas = numpy.array(list(indices))
    relations = []
    for facet in interior_facets:
        source_cell, target_cell = ref_el.connectivity[(sd - 1, sd)][facet]
        target_vertex_ids = topology[sd][target_cell]
        facet_vertex_ids = topology[sd - 1][facet]
        beta = alphas[:, [target_vertex_ids.index(v) for v in facet_vertex_ids]]
        m = degree - beta.sum(axis=1)
        rho = [order.get(0, {}).get(v, 0) for v in facet_vertex_ids]
        match = (m <= order.get(sd - 1, {}).get(facet, 0)) | (degree - beta <= rho).any(axis=1)
        rows, = numpy.nonzero(match & (m > 0))
        if len(rows):
            # Order the constraints by normal layer and facet multiindex.
            rows = rows[numpy.lexsort((*beta[rows].T[::-1], m[rows]))]
            # Equate the target coefficients to those transferred from the source cell.
            target_verts = ref_el.get_vertices_of_subcomplex(target_vertex_ids)
            block = numpy.zeros((len(rows), len(supports)))
            block[:, local_to_global[source_cell]] -= bernstein_transfer_matrix(
                ref_el, degree, target_verts, source_cell)[rows]
            block[numpy.arange(len(rows)), local_to_global[target_cell, rows]] += 1
            relations.append(block)

    if not relations:
        columns = {support: j for j, support in enumerate(supports)}
        ordered = _ordered_columns(ref_el, degree, columns, entity_ids)
        return numpy.equal.outer(ordered, local_to_global.ravel()).astype(float)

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
