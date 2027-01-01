import pytest
import FIAT
import gem
import numpy as np
from finat.physically_mapped import PhysicalGeometry


class MyMapping(PhysicalGeometry):
    def __init__(self, ref_cell, phys_cell):
        self.ref_cell = ref_cell
        self.phys_cell = phys_cell

        self.A, self.b = FIAT.reference_element.make_affine_mapping(
            self.ref_cell.vertices,
            self.phys_cell.vertices)
        self.detA = np.linalg.det(self.A)
        self.Q = np.eye(len(self.A))

    def cell_size(self):
        # Currently, just return 1 so we can compare FIAT dofs
        # to transformed dofs.
        return np.ones((len(self.ref_cell.vertices),))

    def detJ_at(self, point):
        return gem.Literal(self.detA)

    def jacobian_at(self, point):
        A = self.A
        if self.ref_cell.get_spatial_dimension() == 1:
            # The manifold tangent is unsigned; detJ_at carries orientation.
            A = np.abs(A)
        return gem.Literal(A)

    def normalized_reference_edge_tangents(self):
        top = self.ref_cell.get_topology()
        return gem.Literal(
            np.asarray([self.ref_cell.compute_normalized_edge_tangent(i)
                        for i in sorted(top[1])]))

    def reference_normals(self):
        sd = self.ref_cell.get_spatial_dimension()
        top = self.ref_cell.get_topology()
        return gem.Literal(
            np.asarray([self.ref_cell.compute_normal(i)
                        for i in sorted(top[sd-1])]))

    def physical_normals(self):
        sd = self.phys_cell.get_spatial_dimension()
        top = self.phys_cell.get_topology()
        return gem.Literal(
            np.asarray([self.Q @ self.phys_cell.compute_normal(i)
                        for i in sorted(top[sd-1])]))

    def physical_tangents(self):
        top = self.phys_cell.get_topology()
        return gem.Literal(
            np.asarray([self.Q @ self.phys_cell.compute_normalized_edge_tangent(i)
                        for i in sorted(top[1])]))

    def physical_edge_lengths(self):
        top = self.phys_cell.get_topology()
        return gem.Literal(
            np.asarray([self.phys_cell.volume_of_subcomplex(1, i)
                        for i in sorted(top[1])]))

    def physical_points(self, ps, entity=None):
        prefs = ps.points
        A, b = self.A, self.b
        return gem.Literal(np.asarray([A @ x + b for x in prefs]))

    def physical_vertices(self):
        return gem.Literal(self.phys_cell.verts @ self.Q.T)


class ManifoldMapping(MyMapping):
    """The mapping to a planar cell embedded in 3D by a matrix Q with orthonormal columns.

    As in Firedrake, J is rectangular and detJ has the sign of the cell orientation.
    """
    def __init__(self, ref_cell, phys_cell, Q):
        super().__init__(ref_cell, phys_cell)
        orientation = np.sign(self.detA)
        self.Q = Q
        self.A = Q @ self.A
        self.b = Q @ self.b
        self.detA = orientation * np.sqrt(np.linalg.det(self.A.T @ self.A))


class ScaledMapping(MyMapping):

    def cell_size(self):
        # Firedrake interprets this as 2x the circumradius
        verts = np.asarray(self.phys_cell.get_vertices())
        # The circumcenter is equidistant from all vertices
        A = 2 * (verts[1:] - verts[0])
        b = np.sum(verts[1:]**2 - verts[0]**2, axis=1)
        center = np.linalg.solve(A, b)
        cs = 2 * np.linalg.norm(verts[0] - center)
        return np.full((len(verts),), cs)


def scaled_simplex(dim, scale):
    K = FIAT.ufc_simplex(dim)
    K.vertices = scale * np.array(K.vertices)
    return K


@pytest.fixture
def ref_el():
    K = {dim: FIAT.ufc_simplex(dim) for dim in (1, 2, 3)}
    return K


@pytest.fixture
def phys_el():
    K = {dim: FIAT.ufc_simplex(dim) for dim in (1, 2, 3)}
    K[1].vertices = ((0.1,), (1.27,))
    K[2].vertices = ((0.0, 0.1), (1.17, -0.09), (0.15, 1.84))
    K[3].vertices = ((0, 0, 0),
                     (1., 0.1, -0.37),
                     (0.01, 0.987, -.23),
                     (-0.1, -0.2, 1.38))
    return K


@pytest.fixture
def ref_to_phys(ref_el, phys_el):
    return {dim: MyMapping(ref_el[dim], phys_el[dim]) for dim in ref_el}


@pytest.fixture
def ref_to_manifold(ref_el, phys_el):
    Q = np.array([[1, 2], [2, 1], [-2, 2]]) / 3
    return ManifoldMapping(ref_el[2], phys_el[2], Q)


@pytest.fixture
def scaled_ref_to_phys(ref_el):
    return {dim: [ScaledMapping(ref_el[dim], scaled_simplex(dim, 0.5**k)) for k in range(3)]
            for dim in ref_el}
