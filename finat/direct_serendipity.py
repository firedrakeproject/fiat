from itertools import chain, repeat
from types import ModuleType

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
from gem.node import replace_node
from gem.utils import cached_property

from finat.citations import cite
from finat.finiteelementbase import FiniteElementBase
from finat.physically_mapped import DirectlyDefinedElement


class DirectSerendipity(DirectlyDefinedElement, FiniteElementBase):
    """Direct serendipity on physical convex quadrilaterals.

    See Arbogast, Tao and Wang, *Direct serendipity and mixed finite elements
    on convex quadrilaterals*, Theorem 1 for degree two and higher.
    """

    def __init__(self, cell, degree):
        cite("Arbogast2017")

        # These elements only known currently on quads
        assert isinstance(cell, UFCQuadrilateral)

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
        if self.degree == 1:
            return {0: {i: [i] for i in range(4)},
                    1: {i: [] for i in range(4)},
                    2: {0: []}}
        elif self.degree == 2:
            return {0: {i: [i] for i in range(4)},
                    1: {i: [i+4] for i in range(4)},
                    2: {0: []}}
        else:
            return {0: {i: [i] for i in range(4)},
                    1: {i: list(range(4 + i * (self.degree-1),
                                      4 + (i + 1) * (self.degree-1)))
                        for i in range(4)},
                    2: {0: list(range(4 + 4 * (self.degree - 1),
                                      self.space_dimension()))}}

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
    def _deriv_cache(self) -> dict[tuple[int, int], gem.Node]:
        """Cache the basis derivatives before binding the physical coordinates."""
        return {(0, 0): self._basis[2]}

    def basis_evaluation(self, order, ps, entity=None, coordinate_mapping=None):
        '''Return code for evaluating the element at known points on the
        reference element.

        :param order: return derivatives up to this order.
        :param ps: the point set.
        :param entity: the cell entity on which to tabulate.
        '''
        vs, xx, _ = self._basis

        phys_verts = coordinate_mapping.physical_vertices()

        phys_points = gem.partial_indexed(
            coordinate_mapping.physical_points(ps, entity=entity),
            ps.indices)

        repl = dict((vs[idx], phys_verts[idx])
                    for idx in numpy.ndindex(vs.shape))

        repl.update(zip(xx, phys_points))

        # Differentiate at fixed vertices before binding the physical coordinates.
        derivatives = self._deriv_cache
        result = {}
        for n in range(order + 1):
            for alpha in mis(2, n):
                if alpha not in derivatives:
                    i = next(j for j, a in enumerate(alpha) if a)
                    beta = list(alpha)
                    beta[i] -= 1
                    derivatives[alpha] = differentiate(derivatives[tuple(beta)], xx[i])
                result[alpha] = replace_node(derivatives[alpha], repl)
        return result

    def point_evaluation(self, order, point, entity=None, coordinate_mapping=None):
        raise NotImplementedError("Not done yet, sorry!")

    def mapping(self):
        return "physical"


def _coordinates(vs: numpy.ndarray | None, sp: ModuleType) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return independent physical coordinates for the quadrilateral and point.

    Parameters
    ----------
    vs : numpy.ndarray or None
        Physical vertices. Create symbolic vertices when omitted.
    sp : types.ModuleType
        GEM, SymPy or SymEngine.

    Returns
    -------
    tuple of numpy.ndarray
        Vertex coordinates and point coordinates.
    """
    symbol = (lambda name: gem.Variable(name, ())) if sp is gem else sp.Symbol
    if vs is None:
        vs = [[symbol(f"x{i}"), symbol(f"y{i}")] for i in range(4)]
    return numpy.asarray(vs), numpy.asarray([symbol("x"), symbol("y")])


def xysub(x, y):
    return {x[0]: y[0], x[1]: y[1]}


def _at(expr: object, xx: numpy.ndarray, point: tuple | numpy.ndarray) -> object:
    """Evaluate a symbolic expression at a physical point.

    Parameters
    ----------
    expr : object
        Scalar GEM, SymPy or SymEngine expression.
    xx : numpy.ndarray
        Independent variables of the expression.
    point : tuple or numpy.ndarray
        Physical coordinates to substitute.

    Returns
    -------
    object
        Expression with the point coordinates substituted.
    """
    mapping = xysub(xx, point)
    if isinstance(expr, gem.Node):
        return replace_node(expr, {x: gem.as_gem(v) for x, v in mapping.items()})
    return expr.subs(mapping)


def ds1_sym(ct, *, vs=None, sp=symbolics):
    """Constructs lowest-order case of Arbogast's directly defined C^0 serendipity
    elements, which are a special case.

    :arg ct: The cell topology of the reference quadrilateral.
    :kwarg sp: GEM, SymPy or SymEngine.
    :kwarg vs: (Optional) coordinates of cell on which to construct the basis.
        If it is None, this function constructs symbols for the vertices.

    :returns: Arrays of vertex coordinates, independent point coordinates
        and nodal basis functions.
    """
    vs, xx = _coordinates(vs, sp)

    ts = numpy.zeros((4, 2), dtype=object)
    for e in range(4):
        v0id, v1id = ct[1][e][:]
        ts[e, :] = vs[v1id, :] - vs[v0id, :]

    ns = numpy.zeros((4, 2), dtype=object)
    for e in (0, 3):
        ns[e, 0] = -ts[e, 1]
        ns[e, 1] = ts[e, 0]

    for e in (1, 2):
        ns[e, 0] = ts[e, 1]
        ns[e, 1] = -ts[e, 0]

    xstars = numpy.zeros((4, 2), dtype=object)
    for e in range(4):
        v0id, v1id = ct[1][e][:]
        xstars[e, :] = (vs[v0id, :] + vs[v1id])/2

    lams = [(xx-xstars[i, :]) @ ns[i, :] for i in range(4)]

    RV = (lams[0] - lams[1]) / (lams[0] + lams[1])
    RH = (lams[2] - lams[3]) / (lams[2] + lams[3])
    Rs = [RV, RH]

    xis = []
    for e in range(4):
        i = 2*((3-e)//2)
        j = i + 1
        phi = lams[i] * lams[j]
        xis.append(phi * (1 + (-1)**(e+1) * Rs[e//2]) / (2 * _at(phi, xx, xstars[e])))

    r = 0
    for v in range(4):
        phi = lams[1 - v // 2] * lams[3 - v % 2]
        r += (-1)**(v // 2 + v % 2) * phi / _at(phi, xx, vs[v])
    R = r - sum(_at(r, xx, pt) * xi for pt, xi in zip(xstars, xis))

    n03 = numpy.array([[0, -1], [1, 0]]) @ (vs[3, :] - vs[0, :])
    lam03 = (xx - vs[0, :]) @ n03
    n12 = numpy.array([[0, -1], [1, 0]]) @ (vs[2, :] - vs[1, :])
    lam12 = (xx - vs[2, :]) @ n12

    phi0tilde = lam12 - _at(lam12, xx, vs[3]) * (1 + R) / 2
    phi1tilde = lam03 - _at(lam03, xx, vs[2]) * (1 - R) / 2
    phi2tilde = lam03 - _at(lam03, xx, vs[1]) * (1 - R) / 2
    phi3tilde = lam12 - _at(lam12, xx, vs[0]) * (1 + R) / 2

    phis = []
    for i, phitilde in enumerate([phi0tilde, phi1tilde, phi2tilde, phi3tilde]):
        phi = phitilde / _at(phitilde, xx, vs[i])
        phis.append(phi)

    return vs, xx, numpy.asarray(phis)


def newton_dd(nds, fs):
    """Constructs Newton's divided differences for the input arrays,
    which may include symbolic values."""
    n = len(nds)
    mat = numpy.zeros((n, n), dtype=object)
    mat[:, 0] = fs[:]
    for j in range(1, n):
        for i in range(n-j):
            mat[i, j] = (mat[i+1, j-1] - mat[i, j-1]) / (nds[i+j] - nds[i])
    return mat[0, :]


def newton_poly(nds, fs, xsym):
    """Constructs  Lagrange interpolating polynomial passing through
    x values nds and y values fs.  Returns a a symbolic object in terms
    of independent variable xsym."""
    coeffs = newton_dd(nds, fs)
    result = coeffs[-1]
    n = len(coeffs)
    for i in range(n-2, -1, -1):
        result = result * (xsym - nds[i]) + coeffs[i]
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
    :kwarg sp: GEM, SymPy or SymEngine.
    :kwarg vs: (Optional) coordinates of cell on which to construct the basis.
        If it is None, this function constructs symbols for the vertices.

    :returns: Arrays of vertex coordinates, independent point coordinates
        and nodal basis functions.
    """
    vs, xx = _coordinates(vs, sp)

    ts = numpy.zeros((4, 2), dtype=object)
    for e in range(4):
        v0id, v1id = ct[1][e][:]
        ts[e, :] = vs[v1id, :] - vs[v0id, :]

    ns = numpy.zeros((4, 2), dtype=object)
    for e in (0, 3):
        ns[e, 0] = -ts[e, 1]
        ns[e, 1] = ts[e, 0]

    for e in (1, 2):
        ns[e, 0] = ts[e, 1]
        ns[e, 1] = -ts[e, 0]

    # midpoints of each edge
    xstars = numpy.zeros((4, 2), dtype=object)
    for e in range(4):
        v0id, v1id = ct[1][e][:]
        xstars[e, :] = (vs[v0id, :] + vs[v1id])/2

    lams = [(xx-xstars[i, :]) @ ns[i, :] for i in range(4)]

    # # internal functions
    bubble = numpy.prod(lams)

    if r < 4:
        internal_bfs = []
        internal_nodes = []
    elif r == 4:  # Just one point
        xbar = sum(vs[i, 0] for i in range(4)) / 4
        ybar = sum(vs[i, 1] for i in range(4)) / 4
        internal_bfs = [bubble / _at(bubble, xx, (xbar, ybar))]
        internal_nodes = [(xbar, ybar)]
    else:  # build a triangular lattice inside the quad
        dx0 = (vs[1, :] - vs[0, :]) / (r-2)
        dx1 = (vs[2, :] - vs[0, :]) / (r-2)

        # Vertices of the triangle
        v0 = vs[0, :] + dx0 + dx1
        v1 = vs[0, :] + (r-3) * dx0 + dx1
        v2 = vs[0, :] + dx0 + (r-3) * dx1

        # Pardon the fortran, but these are barycentric coordinates...
        bary = numpy.zeros((3,), dtype="object")
        y12 = v1[1] - v2[1]
        x21 = v2[0] - v1[0]
        x02 = v0[0] - v2[0]
        y02 = v0[1] - v2[1]
        det = y12 * x02 + x21 * y02
        delx = xx[0] - v2[0]
        dely = xx[1] - v2[1]
        bary[0] = (y12 * delx + x21 * dely) / det
        bary[1] = (-y02 * delx + x02 * dely) / det
        bary[2] = 1 - bary[0] - bary[1]

        # And this bit directly constructs the Lagrange polynomials
        # of degree r-4 on the triangular lattice inside the triangle.
        # This trick is restricted to equispaced points, but we're on a much
        # lower degree than r.  This bypasses symbolic inversion/etc otherwise
        # required to build the Lagrange polynomials.
        rm4 = r - 4
        lags = []
        internal_nodes = []
        for i in range(rm4, -1, -1):
            for j in range(rm4-i, -1, -1):
                k = rm4 - i - j
                internal_nodes.append((v0 * i + v1 * j + v2 * k)/rm4)
                ii = (i, j, k)
                lag_cur = 1
                for q in range(3):
                    for p in range(ii[q]):
                        lag_cur *= (rm4 * bary[q] - p) / (ii[q] - p)
                lags.append(lag_cur)

        internal_bfs = []
        for lag, nd in zip(lags, internal_nodes):
            foo = lag * bubble
            internal_bfs.append(foo / _at(foo, xx, nd))

    RV = (lams[0] - lams[1]) / (lams[0] + lams[1])
    RH = (lams[2] - lams[3]) / (lams[2] + lams[3])

    # R for each edge (1 on edge, zero on opposite
    Rs = [(1 - RV) / 2, (1 + RV) / 2, (1 - RH) / 2, (1 + RH) / 2]

    nodes1d = [i/r if sp is gem else sp.Rational(i, r) for i in range(1, r)]

    # for each edge:
    # I need its adjacent two edges and its opposite edge
    # This is very 2d specific.
    opposite_edges = {e: [eother for eother in ct[1]
                          if set(ct[1][e]).intersection(ct[1][eother]) == set()][0]
                      for e in ct[1]}
    adjacent_edges = {e: tuple(sorted([eother for eother in ct[1]
                                       if eother != e
                                       and set(ct[1][e]).intersection(ct[1][eother])
                                       != set()]))
                      for e in ct[1]}

    # Use a linear transverse factor in the supplements (Arbogast, Tao and Wang, Theorem 1).
    transverse = {e: lams[i] - lams[j] for e, (i, j) in adjacent_edges.items()}
    edge_nodes = []
    for ed in range(4):
        ((v0x, v0y), (v1x, v1y)) = vs[ct[1][ed], :]
        delx = v1x - v0x
        dely = v1y - v0y
        edge_nodes.append([(v0x+nd*delx, v0y+nd*dely) for nd in nodes1d])

    # subtracts off the value of function at internal nodes times those
    # internal basis functions
    def nodalize(f):
        return f - sum(_at(f, xx, nd) * bf
                       for bf, nd in zip(internal_bfs, internal_nodes))

    edge_bfs = []
    if r == 2:
        for ed in range(4):
            lamadj0 = lams[adjacent_edges[ed][0]]
            lamadj1 = lams[adjacent_edges[ed][1]]
            ephi = lamadj0 * lamadj1 * Rs[ed]
            phi = nodalize(ephi) / _at(ephi, xx, xstars[ed])
            edge_bfs.append([phi])
    else:
        for ed in range(4):
            ((v0x, v0y), (v1x, v1y)) = vs[ct[1][ed], :]
            lam = transverse[ed]
            lam_op = lams[opposite_edges[ed]]

            edge_bfs_cur = []

            for i in range(len(nodes1d)):
                # strike out i:th node
                idcs = [j for j in range(len(nodes1d)) if i != j]
                nodes1d_cur = [nodes1d[j] for j in idcs]
                edge_nodes_cur = [edge_nodes[ed][j]
                                  for j in idcs]

                # construct the 1d interpolation with remaining nodes
                pvals = []
                for nd in edge_nodes_cur:
                    pval_cur = (-1 * _at(lam, xx, nd)**(r-2)
                                / _at(lam_op, xx, nd))
                    pvals.append(pval_cur)

                xt = xx @ ts[ed]
                vt0 = numpy.asarray((v0x, v0y)) @ ts[ed]
                vt1 = numpy.asarray((v1x, v1y)) @ ts[ed]
                p = newton_poly(nodes1d_cur, pvals, (xt-vt0) / (vt1-vt0))

                prebf = (lams[adjacent_edges[ed][0]]
                         * lams[adjacent_edges[ed][1]]
                         * (lams[opposite_edges[ed]] * p
                            + lam**(r-2) * Rs[ed]))

                prebf = nodalize(prebf)
                bfcur = prebf / _at(prebf, xx, edge_nodes[ed][i])
                edge_bfs_cur.append(bfcur)

            edge_bfs.append(edge_bfs_cur)

    # vertex basis functions
    vertex_to_adj_edges = {i: tuple([e for e in ct[1] if i in ct[1][e]])
                           for i in ct[0]}
    vertex_to_off_edges = {i: tuple([e for e in ct[1] if i not in ct[1][e]])
                           for i in ct[0]}

    vertex_bfs = []
    for v in range(4):
        ed0, ed1 = vertex_to_off_edges[v]
        lam0 = lams[ed0]
        lam1 = lams[ed1]

        prebf = lam0 * lam1

        # subtract off edge values
        for adj_ed in vertex_to_adj_edges[v]:
            edge_nodes_cur = edge_nodes[adj_ed]
            edge_bfs_cur = edge_bfs[adj_ed]
            for nd, edbf in zip(edge_nodes_cur, edge_bfs_cur):
                prebf -= _at(lam0 * lam1, xx, nd) * edbf

        bf = nodalize(prebf) / _at(prebf, xx, vs[v])
        vertex_bfs.append(bf)

    bfs = vertex_bfs
    for edbfs in edge_bfs:
        bfs.extend(edbfs)
    bfs.extend(internal_bfs)

    nds = [tuple(vs[i, :]) for i in range(4)]
    for ends in edge_nodes:
        nds.extend(ends)
    nds.extend(internal_nodes)

    return vs, xx, numpy.asarray(bfs)


def ds_sym(ct, r, *, vs=None, sp=symbolics):
    """Symbolically Constructs Arbogast's directly defined C^0 serendipity elements,
    which include all polynomials of degree r plus a couple of rational functions.

    :arg ct: The cell topology of the reference quadrilateral.
    :kwarg sp: GEM, SymPy or SymEngine.
    :kwarg vs: (Optional) coordinates of cell on which to construct the basis.
        If it is None, this function constructs symbols for the vertices.

    :returns: Arrays of vertex coordinates, independent point coordinates
        and nodal basis functions.
    """
    if r == 1:
        return ds1_sym(ct, vs=vs, sp=sp)
    else:
        return dsr_sym(ct, r, vs=vs, sp=sp)
