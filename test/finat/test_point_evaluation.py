import pytest

import FIAT
import finat
import gem
import numpy
from finat.point_set import PointSet
from gem.interpreter import evaluate


def check_basis_evaluation(element, points):
    """Compare the FInAT basis values at a point set with FIAT tabulation."""
    ps = PointSet(points)
    alpha = (0,) * ps.dimension
    table = element.basis_evaluation(0, ps)[alpha]
    values, = evaluate([table])
    expected = element.fiat_equivalent.tabulate(0, ps.points)[alpha]
    numpy.testing.assert_allclose(values.arr, numpy.moveaxis(expected, -1, 0), atol=1e-12)


@pytest.mark.parametrize("family", [finat.BrezziDouglasMariniCubeEdge,
                                    finat.BrezziDouglasMariniCubeFace,
                                    finat.TrimmedSerendipityFace])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_quadrilateral_basis_evaluation(family, degree):
    element = family(FIAT.ufc_cell("quadrilateral"), degree)
    check_basis_evaluation(element, [[0.25, 0.5]])


@pytest.mark.parametrize("family", [finat.TrimmedSerendipityEdge, finat.TrimmedSerendipityCurl,
                                    finat.TrimmedSerendipityDiv, finat.Serendipity, finat.DPC])
@pytest.mark.parametrize("cell_name", ["quadrilateral", "hexahedron"])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_cube_basis_evaluation(family, cell_name, degree):
    cell = FIAT.ufc_cell(cell_name)
    points = numpy.array([[0.25, 0.5, 0.75], [0.5, 0.75, 0.25]])
    check_basis_evaluation(family(cell, degree), points[:, :cell.get_spatial_dimension()])


@pytest.mark.parametrize("degree", [4, 5, 6])
def test_trimmed_serendipity_edge_interior_basis_evaluation(degree):
    element = finat.TrimmedSerendipityEdge(FIAT.ufc_cell("hexahedron"), degree)
    check_basis_evaluation(element, [[0.25, 0.5, 0.75]])


@pytest.mark.parametrize("family", [finat.Lagrange, finat.DiscontinuousLagrange, finat.Bernstein,
                                    finat.DiscontinuousTaylor, finat.BrezziDouglasMarini,
                                    finat.RaviartThomas, finat.Nedelec, finat.NedelecSecondKind,
                                    finat.Regge, finat.HellanHerrmannJohnson])
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("degree", [1, 2])
def test_simplex_basis_evaluation(family, dim, degree):
    element = family(FIAT.ufc_simplex(dim), degree)
    points = numpy.array([[0.25, 0.5, 0.125], [0.125, 0.25, 0.5]])
    check_basis_evaluation(element, points[:, :dim])


@pytest.fixture(params=[1, 2, 3])
def cell(request):
    dim = request.param
    return FIAT.ufc_simplex(dim)


@pytest.mark.parametrize('degree', [1, 2])
def test_cellwise_constant(cell, degree):
    dim = cell.get_spatial_dimension()
    element = finat.Lagrange(cell, degree)
    index = gem.Index()
    point = gem.partial_indexed(gem.Variable('X', (17, dim)), (index,))

    order = 2
    for alpha, table in element.point_evaluation(order, point).items():
        if sum(alpha) < degree:
            assert table.free_indices == (index,)
        else:
            assert table.free_indices == ()


@pytest.mark.parametrize("element,degree", [
    (finat.HsiehCloughTocher, 3),
    (finat.Argyris, 5),
    (finat.MardalTaiWinther, 1),
])
def test_point_evaluation_zany(ref_to_phys, element, degree):
    dim = 2
    ref_cell = ref_to_phys[dim].ref_cell
    phys_cell = ref_to_phys[dim].phys_cell
    A, b = FIAT.reference_element.make_affine_mapping(ref_cell.vertices, phys_cell.vertices)

    ref_pt = numpy.array([0.2, 0.3])
    phys_pt = numpy.dot(A, ref_pt) + b

    finat_kwargs = {}
    if element in {finat.HsiehCloughTocher, finat.Argyris}:
        finat_kwargs["avg"] = True

    order = 0
    point = gem.Literal(ref_pt)
    ref_element = element(ref_cell, degree, **finat_kwargs)
    result = ref_element.point_evaluation(order, point, coordinate_mapping=ref_to_phys[dim])

    phys_element = element(phys_cell, degree, **finat_kwargs).fiat_equivalent
    expected = phys_element.tabulate(order, phys_pt)

    num_dof = ref_element.space_dimension()
    for alpha in result:

        ref_val, = gem.interpreter.evaluate([result[alpha]])

        if phys_element.mapping()[0] == "covariant piola":
            val = numpy.tensordot(ref_val.arr, A, (-1, 0))
        elif phys_element.mapping()[0] == "contravariant piola":
            detA = numpy.linalg.det(A)
            val = numpy.tensordot(ref_val.arr, A/detA, (-1, 1))
        else:
            val = ref_val.arr

        assert numpy.allclose(val, expected[alpha][:num_dof])


if __name__ == '__main__':
    import os
    pytest.main(os.path.abspath(__file__))
