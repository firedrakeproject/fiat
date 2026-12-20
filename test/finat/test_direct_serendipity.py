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
        x, y = ps.points.T
        weights = np.column_stack(((1-x)*(1-y), (1-x)*y, x*(1-y), x*y))
        shape = tuple(i.extent for i in ps.indices) + (self.verts.shape[1],)
        return gem.as_gem((weights @ self.verts).reshape(shape))

    def physical_vertices(self):
        return gem.Literal(self.verts)


def get_pts(cell, deg, vertices=None):
    vs = np.asarray(cell.vertices if vertices is None else vertices)
    pts = list(vs)
    for edge in cell.topology[1].values():
        pts.extend(FIAT.reference_element.make_lattice(vs[list(edge)], deg, 1))
    if deg == 4:
        pts.append(vs.mean(axis=0))
    elif deg > 4:
        # Order the interior nodes by distance from vertex zero in lattice steps.
        steps = [(i, n-i) for n in range(2, deg-1) for i in range(1, n)]
        pts.extend(vs[0] + steps @ (vs[[2, 1]] - vs[0]) / (deg-2))
    return np.asarray(pts)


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


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5, 6])
def test_polynomial_reproduction_on_skew_quad(degree):
    cell = FIAT.ufc_cell("quadrilateral")
    element = finat.DirectSerendipity(cell, degree)
    mapping = MyMapping(cell, [[0.1, 0.2], [0.2, 1.1], [1.3, 0.0], [1.05, 0.9]])
    nodes = get_pts(cell, degree, mapping.verts)
    points = finat.point_set.PointSet(np.array([[0.2, 0.3], [0.4, 0.5]]))
    basis = element.basis_evaluation(0, points, coordinate_mapping=mapping)[0, 0]
    values, = gem.interpreter.evaluate([basis])

    def polynomials(pts):
        x, y = pts.T
        return np.array([x**i * y**j for i in range(degree + 1) for j in range(degree + 1 - i)]).T

    np.testing.assert_allclose(values.arr @ polynomials(nodes), polynomials(mapping.physical_points(points).array),
                               atol=1e-12, rtol=1e-12)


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
    nodes = get_pts(cell, degree, mapping.verts)
    nodal_values = np.prod(nodes, axis=1)

    points = finat.point_set.PointSet(np.array([[0.2, 0.3], [0.4, 0.5]]))
    x, y = mapping.physical_points(points).array.T
    derivative = element.basis_evaluation(sum(alpha), points, coordinate_mapping=mapping)[alpha]
    values, = gem.interpreter.evaluate([derivative])
    expected = x**(1 - alpha[0]) * y**(1 - alpha[1])
    np.testing.assert_allclose(values.arr @ nodal_values, expected, atol=1e-12, rtol=1e-12)


def test_point_evaluation_of_x():
    cell = FIAT.ufc_cell("quadrilateral")
    element = finat.DirectSerendipity(cell, 1)
    mapping = MyMapping(cell, [[0.1, 0.2], [0.2, 1.1], [1.3, 0.0], [1.05, 0.9]])
    points = finat.point_set.PointSet([[0.2, 0.3], [0.4, 0.5]])
    X = gem.Variable("X", points.points.shape)
    point = gem.partial_indexed(X, points.indices)
    basis = element.point_evaluation(0, point, coordinate_mapping=mapping)[0, 0]
    values, = gem.interpreter.evaluate([basis], bindings={X: points.points})
    x = mapping.physical_points(points).array[:, 0]
    np.testing.assert_allclose(values.arr @ mapping.verts[:, 0], x)
