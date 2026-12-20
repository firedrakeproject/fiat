import pytest
import FIAT
import finat
import gem
import numpy as np
from finat.physically_mapped import PhysicalGeometry


class MyMapping(PhysicalGeometry):
    def __init__(self, cell, verts):
        # cell is reference cell, verts is physical vertices
        self.verts = np.asarray(verts)
        self.cell = cell

    def cell_size(self):
        raise NotImplementedError

    def jacobian_at(self, point):
        raise NotImplementedError

    def detJ_at(self, point):
        raise NotImplementedError

    def reference_normals(self):
        raise NotImplementedError

    def physical_normals(self):
        raise NotImplementedError

    def physical_tangents(self):
        raise NotImplementedError

    def physical_edge_lengths(self):
        raise NotImplementedError

    def physical_points(self, ps, entity=None):
        assert entity is None
        prefs = ps.points
        pvs = self.verts
        pps = np.zeros(prefs.shape, dtype=float)
        for i in range(pps.shape[0]):
            pps[i, :] = (pvs[0, :] * (1-prefs[i, 0]) * (1-prefs[i, 1])
                         + pvs[1, :] * (1-prefs[i, 0]) * prefs[i, 1]
                         + pvs[2, :] * prefs[i, 0] * (1-prefs[i, 1])
                         + pvs[3, :] * prefs[i, 0] * prefs[i, 1])
        return gem.Literal(pps)

    def physical_vertices(self):
        return gem.Literal(self.verts)


def get_pts(cell, deg):
    assert cell.shape == FIAT.reference_element.QUADRILATERAL
    L = cell.construct_subelement(1)
    vs = np.asarray(cell.vertices)
    pts = [pt for pt in cell.vertices]
    Lpts = FIAT.reference_element.make_lattice(L.vertices, deg, 1)
    for e in cell.topology[1]:
        Fmap = cell.get_entity_transform(1, e)
        epts = [tuple(Fmap(pt)) for pt in Lpts]
        pts.extend(epts)
    if deg > 3:
        dx0 = (vs[1, :] - vs[0, :]) / (deg-2)
        dx1 = (vs[2, :] - vs[0, :]) / (deg-2)

        internal_nodes = [tuple(vs[0, :] + dx0 * i + dx1 * j)
                          for i in range(1, deg-2)
                          for j in range(1, deg-1-i)]
        pts.extend(internal_nodes)
    return pts


@pytest.mark.parametrize('degree', [1, 2, 3, 4])
def test_kronecker(degree):
    cell = FIAT.ufc_cell("quadrilateral")
    element = finat.DirectSerendipity(cell, degree)
    pts = finat.point_set.PointSet(get_pts(cell, degree))
    vertices = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.1, 1.1), (0.95, 1.01)))
    mapping = MyMapping(cell, vertices)
    z = tuple([0] * cell.get_spatial_dimension())
    vals = element.basis_evaluation(0, pts, coordinate_mapping=mapping)[z]
    numvals = gem.interpreter.evaluate([vals])[0].arr
    assert np.allclose(numvals, np.eye(*numvals.shape))


@pytest.mark.parametrize("degree", [3, 4])
def test_polynomial_reproduction_on_skew_quad(degree):
    cell = FIAT.ufc_cell("quadrilateral")
    element = finat.DirectSerendipity(cell, degree)
    mapping = MyMapping(cell, [[0.1, 0.2], [0.2, 1.1], [1.3, 0.0], [1.05, 0.9]])
    nodes = finat.point_set.PointSet(get_pts(cell, degree))
    points = finat.point_set.PointSet(np.array([[0.2, 0.3], [0.4, 0.5]]))
    basis = element.basis_evaluation(0, points, coordinate_mapping=mapping)[0, 0]
    values, = gem.interpreter.evaluate([basis])

    def polynomials(ps):
        x, y = mapping.physical_points(ps).array.T
        return np.array([x**i * y**j for i in range(degree + 1) for j in range(degree + 1 - i)]).T

    np.testing.assert_allclose(values.arr @ polynomials(nodes), polynomials(points), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("backend", ["sympy", "symengine"])
def test_symbolic_basis_derivative(backend):
    from finat.direct_serendipity import ds_sym, diff

    sp = pytest.importorskip(backend)
    cell = FIAT.ufc_cell("quadrilateral")
    vertices = np.asarray(cell.get_vertices(), dtype=int)
    _, xx, basis = ds_sym(cell.topology, 2, vs=vertices, sp=sp)
    weights = np.prod(get_pts(cell, 2), axis=1)
    xy = sum(w * phi for w, phi in zip(weights, basis))
    assert np.isclose(float(diff(xy, xx, (1, 1)).subs(dict(zip(xx, [0.3, 0.6])))), 1)


@pytest.mark.parametrize("degree", [2, 3, 4])
@pytest.mark.parametrize("alpha", [(1, 0), (0, 1), (1, 1)])
def test_physical_derivative_of_xy(degree, alpha):
    cell = FIAT.ufc_cell("quadrilateral")
    element = finat.DirectSerendipity(cell, degree)
    mapping = MyMapping(cell, [[0.1, 0.2], [0.2, 1.1], [1.3, 0.0], [1.05, 0.9]])
    nodes = finat.point_set.PointSet(get_pts(cell, degree))
    nodal_values = np.prod(mapping.physical_points(nodes).array, axis=1)

    points = finat.point_set.PointSet(np.array([[0.2, 0.3], [0.4, 0.5]]))
    x, y = mapping.physical_points(points).array.T
    derivative = element.basis_evaluation(sum(alpha), points, coordinate_mapping=mapping)[alpha]
    values, = gem.interpreter.evaluate([derivative])
    expected = x**(1 - alpha[0]) * y**(1 - alpha[1])
    np.testing.assert_allclose(values.arr @ nodal_values, expected, atol=1e-12, rtol=1e-12)
