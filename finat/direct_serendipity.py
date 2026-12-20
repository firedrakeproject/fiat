from itertools import chain, repeat

import gem
import numpy
import sympy
try:
    import symengine
    symbolics = symengine
except ImportError:
    symbolics = sympy
from FIAT.polynomial_set import mis
from FIAT.reference_element import UFCQuadrilateral
from gem.differentiation import differentiate
from gem.node import Memoizer
from gem.unconcatenate import replace_node
from gem.utils import cached_property

from finat.citations import cite
from finat.finiteelementbase import FiniteElementBase
from finat.physically_mapped import DirectlyDefinedElement, adjugate_and_determinant
from finat.point_set import PointSingleton


class DirectSerendipity(DirectlyDefinedElement, FiniteElementBase):
    """Direct serendipity on physical convex quadrilaterals.

    See Arbogast, Tao and Wang, *Direct serendipity and mixed finite elements
    on convex quadrilaterals*, Theorems 1 and 2.
    """

    def __init__(self, cell, degree):
        cite("Arbogast2017")
        cite("Arbogast2022")

        if not isinstance(cell, UFCQuadrilateral) or degree < 1:
            raise ValueError("Direct serendipity requires a quadrilateral and degree at least one")

        self._cell = cell
        self._degree = degree

    @property
    def cell(self):
        return self._cell

    @property
    def complex(self):
        return self._cell

    @property
    def degree(self):
        return self._degree

    @property
    def formdegree(self):
        return 0

    def entity_dofs(self):
        n = self.degree - 1
        return {0: {v: [v] for v in range(4)},
                1: {e: list(range(4 + e*n, 4 + (e+1)*n)) for e in range(4)},
                2: {0: list(range(4 + 4*n, self.space_dimension()))}}

    def space_dimension(self):
        return 4 if self.degree == 1 else (self.degree+1)*(self.degree+2)//2 + 2

    @property
    def index_shape(self):
        return (self.space_dimension(),)

    @property
    def value_shape(self):
        return ()

    @cached_property
    def _basis(self):
        vs, xx, phis = ds_sym(self.cell.topology, self.degree, sp=gem)
        return vs, xx, gem.ListTensor(phis)

    @cached_property
    def _partial_derivatives(self) -> tuple[Memoizer, ...]:
        """Return the physical partial derivative operators at fixed vertices."""
        return tuple(map(differentiate, self._basis[1]))

    def basis_evaluation(self, order, ps, entity=None, coordinate_mapping=None):
        '''Return code for evaluating the element at known points on the
        reference element.

        :param order: return derivatives up to this order.
        :param ps: the point set.
        :param entity: the cell entity on which to tabulate.
        '''
        vs, xx, basis = self._basis

        phys_verts = coordinate_mapping.physical_vertices()
        phys_points = gem.partial_indexed(
            coordinate_mapping.physical_points(ps, entity=entity),
            ps.indices)

        repl = {vs[idx]: phys_verts[idx] for idx in numpy.ndindex(vs.shape)}
        repl.update(zip(xx, phys_points))

        # Differentiate at fixed vertices before binding the physical coordinates.
        dx, dy = self._partial_derivatives
        derivatives = {(0, 0): basis}
        for n in range(1, order + 1):
            for i, j in mis(2, n):
                derivatives[i, j] = dx(derivatives[i-1, j]) if i else dy(derivatives[i, j-1])
        return {alpha: replace_node(phi, repl) for alpha, phi in derivatives.items()}

    def point_evaluation(self, order, point, entity=None, coordinate_mapping=None):
        """Tabulate at a symbolic reference point with arbitrary free indices."""
        ps = PointSingleton(tuple(point))
        return self.basis_evaluation(order, ps, entity, coordinate_mapping)

    def mapping(self):
        return "physical"


def ds1_sym(ct, *, vs=None, sp=symbolics):
    """Constructs lowest-order case of Arbogast's directly defined C^0 serendipity
    elements, which are a special case.

    :arg ct: The cell topology of the reference quadrilateral.
    :kwarg vs: (Optional) coordinates of cell on which to construct the basis.
        If it is None, this function constructs symbols for the vertices.
    :kwarg sp: GEM, SymPy or SymEngine.

    :returns: Arrays of vertex coordinates, independent point coordinates
        and nodal basis functions.
    """
    # Interpolate alternating vertex values and zero edge midpoints in DS_2 (41)-(42).
    vs, xx, phi = dsr_sym(ct, 2, vs=vs, sp=sp)
    R = phi[0] - phi[1] - phi[2] + phi[3]

    # Resolve the affine coordinates along the two diagonals (37)-(40).
    s03, s12 = (1 + R) / 2, (1 - R) / 2
    diagonals = numpy.array([vs[3] - vs[0], vs[2] - vs[1]])
    adj, det = adjugate_and_determinant(diagonals)
    phi3, phi2 = (xx - vs[0] * s03 - vs[1] * s12) @ adj / det
    return vs, xx, numpy.array([s03 - phi3, s12 - phi2, phi2, phi3])


def newton_dd(nds, fs):
    """Constructs Newton's divided differences for the input arrays,
    which may include symbolic values."""
    nds = numpy.asarray(nds)
    coeffs = numpy.array(fs, dtype=object)
    for j in range(1, len(nds)):
        coeffs[j:] = numpy.diff(coeffs[j-1:], axis=0) / (nds[j:] - nds[:-j])
    return coeffs


def newton_poly(nds, fs, xsym):
    """Evaluate the Newton interpolants of fs at xsym, with nodes along the first axis."""
    coeffs = newton_dd(nds, fs)
    result = coeffs[-1]
    n = len(coeffs)
    for i in range(n-2, -1, -1):
        result = (xsym - nds[i]) * result + coeffs[i]
    return result


def diff(expr, xx, alpha):
    """Differentiate expr with respect to xx.

    :arg expr: SymPy or SymEngine expression to differentiate.
    :arg xx: iterable of coordinates to differentiate with respect to.
    :arg alpha: derivative multiindex, one entry for each entry of xx
        indicating how many derivatives in that direction.
    :returns: Differentiated symbolic expression."""
    if isinstance(expr, sympy.Expr):
        return expr.diff(*(zip(xx, alpha)))
    else:
        return symengine.diff(expr, *(chain(*(repeat(x, a) for x, a in zip(xx, alpha)))))


def dsr_sym(ct, r, *, vs=None, sp=symbolics):
    """Constructs higher-order (>= 2) case of Arbogast's directly defined C^0 serendipity
    elements, which include all polynomials of degree r plus a couple of rational
    functions.

    :arg ct: The cell topology of the reference quadrilateral.
    :arg r: The polynomial degree of the element.
    :kwarg vs: (Optional) coordinates of cell on which to construct the basis.
        If it is None, this function constructs symbols for the vertices.
    :kwarg sp: GEM, SymPy or SymEngine.

    :returns: Arrays of vertex coordinates, independent point coordinates
        and nodal basis functions.
    """
    symbol = (lambda name: gem.Variable(name, ())) if sp is gem else sp.Symbol
    if vs is None:
        vs = [[symbol(f"x{i}"), symbol(f"y{i}")] for i in range(4)]
    vs = numpy.asarray(vs)
    xx = numpy.array([symbol("x"), symbol("y")])

    # Construct the interior Lagrange basis on the triangular lattice.
    if r < 4:
        internal_nodes = numpy.empty((0, 2), dtype=object)
        lags = numpy.empty(0, dtype=object)
    elif r == 4:
        internal_nodes = vs.mean(axis=0, keepdims=True)
        lags = numpy.ones(1, dtype=object)
    else:
        degree = r - 4
        dx = (vs[1:3] - vs[0]) / (r - 2)
        v0 = vs[0] + dx.sum(axis=0)
        triangle = numpy.vstack((v0, v0 + degree * dx))
        indices = numpy.array(mis(3, degree))
        internal_nodes = indices @ triangle / degree

        adj, det = adjugate_and_determinant(triangle[:2] - triangle[2])
        b0, b1 = (xx - triangle[2]) @ adj / det
        bary = numpy.array([b0, b1, 1 - b0 - b1])
        lags = numpy.ones(len(indices), dtype=object)
        for k in range(degree):
            i, j = numpy.nonzero(indices > k)
            numpy.multiply.at(lags, i, (degree * bary[j] - k) / (indices[i, j] - k))

    starts, ends = vs[numpy.array(list(ct[1].values())).T]
    tangents = ends - starts
    normals = tangents @ numpy.array([[0, 1], [-1, 0]])
    normals[[1, 2]] *= -1
    midpoints = (starts + ends) / 2

    def edge_distances(points: numpy.ndarray) -> numpy.ndarray:
        """Return the four scaled signed distances at each physical point."""
        return ((points[..., None, :] - midpoints) * normals).sum(axis=-1)

    # Tabulate each function at x and the interior nodes for (28) and (30).
    points = numpy.vstack((xx, internal_nodes))
    lam = edge_distances(points)
    bubble = lam.prod(axis=1)
    internal_bfs = lags * bubble[0] / bubble[1:]

    def nodalize(values: numpy.ndarray) -> numpy.ndarray:
        """Subtract the interior interpolant from each column."""
        return values[0] - internal_bfs @ values[1:]

    nodes1d = numpy.array([i/r if sp is gem else sp.Rational(i, r) for i in range(1, r)])
    edge_nodes = starts[:, None, :] + nodes1d[:, None] * tangents[:, None, :]
    edge_lam = edge_distances(edge_nodes)
    # Skip the target node in each column of the interpolation data.
    others = numpy.arange(r - 2)[:, None]
    others = others + (others >= numpy.arange(r - 1))

    edge_bfs = []
    for e, edge in ct[1].items():
        opposite, = (f for f, other in ct[1].items() if set(edge).isdisjoint(other))
        i, j = (f for f in ct[1] if f not in (e, opposite))
        R = lam[:, opposite] / (lam[:, e] + lam[:, opposite])
        values = edge_lam[e]
        scale = values[:, i] * values[:, j]
        if r == 2:
            q = R[:, None]
        else:
            # Interpolate on all but the target node of each edge function (25)-(27).
            transverse = (lam[:, i] - lam[:, j])**(r - 2)
            trace = (values[:, i] - values[:, j])**(r - 2)
            pvals = -trace / values[:, opposite]
            t = (points - starts[e]) @ tangents[e] / (tangents[e] @ tangents[e])
            # Append each target node to the points for its interpolant.
            ts = numpy.vstack((numpy.broadcast_to(t[:, None], (len(t), r - 1)), nodes1d))
            p = numpy.broadcast_to(newton_poly(nodes1d[others], pvals[others], ts), ts.shape)
            q = lam[:, opposite, None] * p[:-1] + (transverse * R)[:, None]
            scale = scale * (values[:, opposite] * p[-1] + trace)

        edge_bfs.append(nodalize((lam[:, i] * lam[:, j])[:, None] * q) / scale)

    # Subtract the edge and interior interpolants from each vertex product (29)-(30).
    vertex_lam = edge_distances(vs)
    vertex_bfs = []
    for v in ct[0]:
        i, j = (e for e, edge in ct[1].items() if v not in edge)
        phi = nodalize(lam[:, i] * lam[:, j])
        for e, edge in ct[1].items():
            if v in edge:
                phi -= (edge_lam[e, :, i] * edge_lam[e, :, j]) @ edge_bfs[e]
        vertex_bfs.append(phi / (vertex_lam[v, i] * vertex_lam[v, j]))

    return vs, xx, numpy.concatenate((vertex_bfs, *edge_bfs, internal_bfs))


def ds_sym(ct, r, *, vs=None, sp=symbolics):
    """Construct the degree-r direct serendipity basis on a physical quadrilateral.

    :arg ct: The cell topology of the reference quadrilateral.
    :arg r: The polynomial degree of the element.
    :kwarg vs: (Optional) coordinates of cell on which to construct the basis.
        If it is None, this function constructs symbols for the vertices.
    :kwarg sp: GEM, SymPy or SymEngine.

    :returns: Arrays of vertex coordinates, independent point coordinates
        and nodal basis functions.
    """
    if r == 1:
        return ds1_sym(ct, vs=vs, sp=sp)
    else:
        return dsr_sym(ct, r, vs=vs, sp=sp)
