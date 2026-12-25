import FIAT
import finat
import gem
import numpy as np
import pytest
import pprint
from math import comb
from itertools import chain

from gem.interpreter import evaluate
from finat.fiat_elements import FiatElement
from finat.point_set import PointSet
from finat.physically_mapped import PhysicallyMappedElement
from finat.physically_mapped import adjugate_and_determinant


def test_rectangular_adjugate_and_determinant():
    J = gem.Literal(np.array([[3., 0.], [0., 4.], [0., 0.]]))
    J = np.array([[J[i, k] for k in range(2)] for i in range(3)], dtype=object)
    adjJ, detJ = adjugate_and_determinant(J)
    assert evaluate([detJ])[0].arr == pytest.approx(12.)
    K = evaluate([gem.ListTensor(adjJ.T)])[0].arr
    assert np.allclose(K, [[4, 0], [0, 3], [0, 0]])
    adjJ = evaluate([gem.ListTensor(adjJ)])[0].arr
    assert adjJ.shape == (2, 3)
    assert np.allclose(adjJ, [[4, 0, 0], [0, 3, 0]])


@pytest.fixture(params=["positive", "negative"])
def phys_el(request):
    K = {dim: FIAT.ufc_simplex(dim) for dim in (1, 2, 3)}
    K[1].vertices = ((0.1,), (1.27,))
    K[2].vertices = ((0.0, 0.1), (1.17, -0.09), (0.15, 1.84))
    K[3].vertices = ((0, 0, 0),
                     (1., 0.1, -0.37),
                     (0.01, 0.987, -.23),
                     (-0.1, -0.2, 1.38))
    if request.param == "negative":
        # swap two vertices to reverse the orientation
        for dim in K:
            v = list(K[dim].vertices)
            if dim == 1:
                v[0], v[1] = v[1], v[0]
            else:
                v[1], v[2] = v[2], v[1]
            K[dim].vertices = tuple(v)
    return K


def make_unisolvent_points(element, interior=False):
    degree = element.degree()
    ref_complex = element.get_reference_complex()
    top = ref_complex.get_topology()
    pts = []
    if interior:
        dim = ref_complex.get_spatial_dimension()
        for entity in top[dim]:
            pts.extend(ref_complex.make_points(dim, entity, degree+dim+1, variant="gll"))
    else:
        for dim in top:
            for entity in top[dim]:
                pts.extend(ref_complex.make_points(dim, entity, degree, variant="gll"))
    return pts


def check_zany_mapping(element, ref_to_phys, *args, **kwargs):
    phys_cell = ref_to_phys.phys_cell
    ref_cell = ref_to_phys.ref_cell
    phys_element = element(phys_cell, *args, **kwargs).fiat_equivalent
    finat_element = element(ref_cell, *args, **kwargs)

    ref_element = finat_element._element
    ref_cell = ref_element.get_reference_element()
    phys_cell = phys_element.get_reference_element()
    sd = ref_cell.get_spatial_dimension()

    shape = ref_element.value_shape()
    ref_pts = make_unisolvent_points(ref_element, interior=True)
    ref_vals = ref_element.tabulate(0, ref_pts)[(0,)*sd]

    phys_pts = make_unisolvent_points(phys_element, interior=True)
    phys_vals = phys_element.tabulate(0, phys_pts)[(0,)*sd]

    mapping = ref_element.mapping()[0]
    if mapping == "affine":
        ref_vals_piola = ref_vals
    else:
        # Piola map the reference elements
        J, b = FIAT.reference_element.make_affine_mapping(ref_cell.vertices,
                                                          phys_cell.vertices)
        K = []
        if "covariant" in mapping:
            K.append(np.linalg.inv(J).T)
        if "contravariant" in mapping:
            K.append(J / np.linalg.det(J))

        if len(shape) == 2:
            piola_map = lambda x: K[0] @ x @ K[-1].T
        else:
            piola_map = lambda x: K[0] @ x

        ref_vals_piola = np.zeros(ref_vals.shape)
        for i in range(ref_vals.shape[0]):
            for k in range(ref_vals.shape[-1]):
                ref_vals_piola[i, ..., k] = piola_map(ref_vals[i, ..., k])

    # Zany map the results
    num_bfs = phys_element.space_dimension()
    num_dofs = finat_element.space_dimension()
    if isinstance(finat_element, PhysicallyMappedElement):
        Mgem = finat_element.basis_transformation(ref_to_phys)
        M = evaluate([Mgem])[0].arr
        ref_vals_zany = np.tensordot(M, ref_vals_piola, (-1, 0))
    else:
        M = np.eye(num_dofs, num_bfs)
        ref_vals_zany = ref_vals_piola

    # Solve for the basis transformation and compare results
    Phi = ref_vals_piola.reshape(num_bfs, -1)
    phi = phys_vals.reshape(num_bfs, -1)
    Vh, residual, *_ = np.linalg.lstsq(Phi.T, phi.T)
    Mh = Vh.T
    Mh = Mh[:num_dofs]
    tol = 1E-10
    Mh[abs(Mh) < tol] = 0
    M[abs(M) < tol] = 0

    delta = M.T - Mh.T
    delta[abs(delta) < tol] = 0
    with np.errstate(divide='ignore', invalid='ignore'):
        error = delta / Mh.T
    error[error != error] = 0
    error[delta == 0] = 0
    error[abs(error) < tol] = 0

    inds = tuple(map(np.unique, np.nonzero(error)))
    error = error[np.ix_(*inds)]
    error[error != 0] += 1

    pp = pprint.PrettyPrinter(width=140, compact=True)
    assert np.allclose(residual, 0), pp.pformat((np.round(error, 8).tolist(), *inds))
    assert np.allclose(ref_vals_zany, phys_vals[:num_dofs]), pp.pformat((np.round(error, 8).tolist(), *inds))


@pytest.mark.parametrize("element, degree", [
    *((finat.Hermite, k) for k in range(3, 6)),
])
def test_C1_interval(ref_to_phys, element, degree):
    check_zany_mapping(element, ref_to_phys[1], degree)


@pytest.mark.parametrize("element", [
                         finat.Morley,
                         finat.Hermite,
                         finat.ReducedHermite,
                         finat.Bell,
                         finat.WuXuH3NC,
                         finat.WuXuRobustH3NC,
                         ])
def test_C1_triangle(ref_to_phys, element):
    check_zany_mapping(element, ref_to_phys[2])


def test_rotated_bernardi_raugel(ref_to_phys):
    check_zany_mapping(finat.BernardiRaugel, ref_to_phys[2], rotated=True)


@pytest.mark.parametrize("element", [
                         finat.Morley,
                         finat.Hermite,
                         finat.ReducedHermite,
                         finat.Walkington,
                         finat.ReducedWalkington,
                         ])
def test_C1_tetrahedron(ref_to_phys, element):
    check_zany_mapping(element, ref_to_phys[3])


@pytest.mark.parametrize("element", [
                         finat.QuadraticPowellSabin6,
                         finat.QuadraticPowellSabin12,
                         finat.ReducedHsiehCloughTocher,
                         ])
def test_C1_macroelements(ref_to_phys, element):
    kwargs = {}
    if element == finat.QuadraticPowellSabin12:
        kwargs = dict(avg=True)
    check_zany_mapping(element, ref_to_phys[2], **kwargs)


@pytest.mark.parametrize("element, degree", [
    *((finat.Argyris, k) for k in range(5, 8)),
    *((finat.HsiehCloughTocher, k) for k in range(3, 6)),
    *((finat.AlfeldC2, k) for k in range(5, 7)),
    *((finat.BrambleZlamalC2, k) for k in range(9, 11)),
])
def test_high_order_Ck_elements(ref_to_phys, element, degree):
    check_zany_mapping(element, ref_to_phys[2], degree, avg=True)


def test_argyris_point(ref_to_phys):
    check_zany_mapping(finat.Argyris, ref_to_phys[2], variant="point")


zany_piola_elements = {
    2: [
        finat.ReducedArnoldQin,
        finat.ArnoldWinther,
        finat.ArnoldWintherNC,
    ],
    3: [
        finat.MardalTaiWinther,
        finat.BernardiRaugel,
        finat.BernardiRaugelBubble,
        finat.AlfeldSorokina,
        finat.ChristiansenHu,
        finat.JohnsonMercier,
        finat.GuzmanNeilanFirstKindH1,
        finat.GuzmanNeilanSecondKindH1,
        finat.GuzmanNeilanBubble,
        finat.GuzmanNeilanH1div,
    ],
}


@pytest.mark.parametrize("dimension, element", [
    *((2, e) for e in zany_piola_elements[2]),
    *((2, e) for e in zany_piola_elements[3]),
    *((3, e) for e in zany_piola_elements[3]),
])
def test_piola(ref_to_phys, element, dimension):
    check_zany_mapping(element, ref_to_phys[dimension])


class UnreducedArnoldWinther(PhysicallyMappedElement, FiatElement):
    """The Arnold-Winther element with its divergence constraint dofs exposed."""
    def __init__(self, cell, degree=3):
        super().__init__(FIAT.ArnoldWinther(cell, degree))


def test_unreduced_arnold_winther(ref_to_phys):
    check_zany_mapping(UnreducedArnoldWinther, ref_to_phys[2])


@pytest.mark.parametrize("dimension, element, degree", [
    (3, finat.MardalTaiWinther, 2),
    (3, finat.GuzmanNeilanFirstKindH1, 2),
    (3, finat.BernardiRaugel, 2),
])
def test_high_order_stokes_elements(ref_to_phys, element, dimension, degree):
    check_zany_mapping(element, ref_to_phys[dimension], degree)


@pytest.mark.parametrize("element, degree, variant", [
    *((finat.HuZhang, k, v) for v in ("integral", "point") for k in range(3, 6)),
])
def test_piola_triangle_high_order(ref_to_phys, element, degree, variant):
    check_zany_mapping(element, ref_to_phys[2], degree, variant)


@pytest.mark.parametrize("element, degree", [
                         *((finat.Regge, k) for k in range(3)),
                         *((finat.HellanHerrmannJohnson, k) for k in range(3)),
                         *((finat.GopalakrishnanLedererSchoberlFirstKind, k) for k in range(1, 4)),
                         *((finat.GopalakrishnanLedererSchoberlSecondKind, k) for k in range(0, 3)),
                         ])
@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("variant", [None, "alfeld"])
def test_affine(ref_to_phys, element, degree, variant, dimension):
    check_zany_mapping(element, ref_to_phys[dimension], degree, variant=variant)


@pytest.mark.parametrize("element", [finat.BrezziDouglasMarini, finat.NedelecSecondKind])
@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("variant", [None, "iso"])
def test_macro_piola(ref_to_phys, element, degree, variant, dimension):
    check_zany_mapping(element, ref_to_phys[dimension], degree, variant=variant)


def check_dual_evaluation(element, ref_to_phys, *args, **kwargs):
    """The physical nodes are dual to the physical basis functions."""
    finat_element = element(ref_to_phys.ref_cell, *args, **kwargs)
    sd = ref_to_phys.ref_cell.get_spatial_dimension()
    Q, x = finat_element.dual_basis
    Q = finat_element.dual_transformation(Q, coordinate_mapping=ref_to_phys)
    phi = finat_element.basis_evaluation(0, x, coordinate_mapping=ref_to_phys)[(0,)*sd]

    i, j = gem.indices(2)
    shape_indices = gem.indices(len(phi.shape) - 1)
    expr = gem.IndexSum(Q[(i, *shape_indices)] * phi[(j, *shape_indices)],
                        (*x.indices, *shape_indices))
    result = evaluate([gem.ComponentTensor(expr, (i, j))])[0].arr
    assert np.allclose(result, np.eye(finat_element.space_dimension()))


# FInAT has no dual basis for elements with derivative nodes
dual_basis_elements = [e for e in zany_piola_elements[3]
                       if e not in (finat.AlfeldSorokina, finat.GuzmanNeilanH1div)]


@pytest.mark.parametrize("dimension, element", [
    *((2, e) for e in zany_piola_elements[2]),
    *((2, e) for e in dual_basis_elements),
    *((3, e) for e in dual_basis_elements),
])
def test_dual_evaluation(ref_to_phys, element, dimension):
    check_dual_evaluation(element, ref_to_phys[dimension])


class SymbolicMapping:
    def __init__(self, sd, gdim=None):
        self.J = gem.Variable("J", (gdim or sd, sd))
        self.detJ = gem.Variable("detJ", ())
        self.h = gem.Variable("h", (sd + 1,))

    def detJ_at(self, point):
        return self.detJ

    def jacobian_at(self, point):
        return self.J

    def cell_size(self):
        return self.h


@pytest.mark.parametrize("element", [
    finat.Hermite, finat.Argyris, finat.HsiehCloughTocher,
    finat.Morley, finat.MardalTaiWinther, finat.JohnsonMercier,
])
@pytest.mark.parametrize("frame", [
    pytest.param(np.array([[1, 0], [0, 1], [0, 0]]), id="horizontal"),
    pytest.param(np.array([[0, 0], [0, 1], [-1, 0]]), id="vertical"),
    pytest.param(np.array([[1, 2], [2, 1], [-2, 2]]) / 3, id="oblique"),
    pytest.param(np.array([[-0.5, 0], [0, 1], [np.sqrt(3) / 2, 0]]), id="rotated-120"),
    pytest.param(np.array([[-1, 0], [0, 1], [1e-10, 0]]), id="near-south-pole"),
    pytest.param(np.array([[1, 0], [0, -1], [0, 0]]), id="downward"),
])
def test_planar_embedding(ref_to_phys, element, frame):
    """An oriented isometry preserves the transformation in tangent coordinates."""
    planar = ref_to_phys[2]
    embedded = SymbolicMapping(*frame.shape[::-1])
    fe = element(planar.ref_cell)
    expected, = evaluate([fe.basis_transformation(planar)])
    bindings = {embedded.J: frame @ planar.A,
                embedded.detJ: np.array(np.linalg.det(planar.A)),
                embedded.h: planar.cell_size()}
    actual, = evaluate([fe.basis_transformation(embedded)], bindings)
    np.testing.assert_allclose(actual.arr, expected.arr, atol=1e-12)


def test_morley_conormal_derivatives(ref_to_phys):
    """The mean co-normal derivatives of the mapped Morley basis are dual to the edge nodes."""
    planar = ref_to_phys[2]
    cell = planar.ref_cell
    element = finat.Morley(cell)
    frame = np.array([[1, 2], [2, 1], [-2, 2]]) / 3
    J = frame @ planar.A
    normal = np.cross(*frame.T)
    edges = np.array(list(cell.get_topology()[1].values()))
    endpoints = np.array(cell.get_vertices())[edges]
    tangents = (endpoints[:, 1] - endpoints[:, 0]) @ J.T
    conormals = np.cross(tangents, normal) / np.linalg.norm(tangents, axis=1)[:, None]

    # The average of a linear derivative equals its value at the midpoint.
    mapping = SymbolicMapping(2, 3)
    bindings = {mapping.J: J, mapping.detJ: np.array(np.linalg.det(planar.A)),
                mapping.h: planar.cell_size()}
    tab = element.basis_evaluation(1, PointSet(endpoints.mean(axis=1)), coordinate_mapping=mapping)
    dx, dy = evaluate([tab[1, 0], tab[0, 1]], bindings)
    gradients = np.stack([dx.arr, dy.arr], axis=-1) @ np.linalg.pinv(J)
    derivatives = np.einsum("eij,ej->ei", gradients, conormals)
    edge_dofs = list(chain.from_iterable(element.entity_dofs()[1].values()))
    np.testing.assert_allclose(derivatives, np.eye(element.space_dimension())[edge_dofs], atol=1e-12)


def transformations(element, sd):
    B = element._vandermonde_matrix(SymbolicMapping(sd))
    return (B.array(), B.inverse_array())


def nonzeros(row):
    return {j for j, entry in enumerate(row) if not isinstance(entry, gem.Zero)}


@pytest.mark.parametrize("element, degree, first_degree", [
    (finat.HsiehCloughTocher, 3, 3),
    (finat.HsiehCloughTocher, 4, 3),
    (finat.HsiehCloughTocher, 5, 3),
    (finat.Argyris, 5, 5),
    (finat.Argyris, 6, 5),
    (finat.Argyris, 7, 5),
])
def test_edge_moment_sparsity(element, degree, first_degree):
    """Integration by parts couples a normal moment to its endpoints and matching trace moment."""
    cell = FIAT.ufc_simplex(2)
    element = element(cell, degree, avg=True)
    B, V = transformations(element, 2)
    dofs = element._element.entity_dofs()
    k = degree - first_degree
    for edge, edge_dofs in dofs[1].items():
        endpoints = {dofs[0][v][0] for v in cell.get_topology()[1][edge]}
        for mode, i in enumerate(edge_dofs[:k + 1]):
            # Integral p_i d_t f = [p_i f] - Integral p_i' f.
            expected = {i} | endpoints
            if mode:
                expected.add(edge_dofs[k + mode])
            assert nonzeros(B[i]) == expected
            assert nonzeros(V[i]) == expected
        for i in edge_dofs[k + 1:]:
            assert nonzeros(B[i]) == {i}
            assert nonzeros(V[i]) == {i}


@pytest.mark.parametrize("sd, element, degree", [
    (2, finat.Hermite, 3),
    (3, finat.Hermite, 3),
    (2, finat.Argyris, 5),
    (2, finat.AlfeldC2, 5),
    (2, finat.BrambleZlamalC2, 9),
    (3, finat.Walkington, 5),
])
def test_vertex_jet_sparsity(sd, element, degree):
    """An affine chain rule mixes only derivatives of the same order at the same vertex."""
    element = element(FIAT.ufc_simplex(sd), degree)
    B, V = transformations(element, sd)
    for dofs in element._element.entity_dofs()[0].values():
        for i in dofs:
            order = element._element.dual_basis()[i].max_deriv_order
            expected = {j for j in dofs if element._element.dual_basis()[j].max_deriv_order == order}
            assert nonzeros(B[i]) == expected
            assert nonzeros(V[i]) == expected


@pytest.mark.parametrize("sd, order", [(2, 1), (3, 1), (3, 2)])
def test_piola_facet_sparsity(sd, order):
    """MTW normal moments are invariant; each tangential moment couples only to matching normal weights."""
    element = finat.MardalTaiWinther(FIAT.ufc_simplex(sd), order)
    B, V = transformations(element, sd)
    nnormal = comb(order + sd - 1, sd - 1)
    for dofs in element._element.entity_dofs()[sd - 1].values():
        for i in dofs[:nnormal]:
            assert nonzeros(B[i]) == {i}
            assert nonzeros(V[i]) == {i}
        for mode, i in enumerate(dofs[nnormal:]):
            # Constant tangents pair with the constant normal moment;
            # the 3D radial tangent pairs with the two linear normal moments.
            normal_dofs = dofs[1:3] if mode == 2 else dofs[:1]
            expected = {i, *normal_dofs}
            assert nonzeros(B[i]) == expected
            assert nonzeros(V[i]) == expected


@pytest.mark.parametrize("sd, element, degree", [
    (2, finat.Bell, 5),
    (2, finat.ReducedHsiehCloughTocher, 3),
    (2, finat.MardalTaiWinther, 1),
    (3, finat.MardalTaiWinther, 2),
    (2, finat.ArnoldWinther, 3),
    (3, finat.Walkington, 5),
])
def test_entity_closure_sparsity(sd, element, degree):
    """Back-substitution introduces no couplings outside entity closures, including constraints."""
    element = element(FIAT.ufc_simplex(sd), degree)
    B, V = transformations(element, sd)
    closures = element._element.entity_closure_dofs()
    for entities in closures.values():
        for closure_dofs in entities.values():
            allowed = set(closure_dofs)
            for i in closure_dofs:
                assert nonzeros(B[i]) <= allowed
                assert nonzeros(V[i]) <= allowed

    ndof = element.space_dimension()
    M = element.basis_transformation(SymbolicMapping(sd)).array
    assert M.shape == (ndof, element._element.space_dimension())
    assert np.array_equal([[isinstance(entry, gem.Zero) for entry in row] for row in M],
                          [[isinstance(entry, gem.Zero) for entry in row] for row in V[:, :ndof].T])
