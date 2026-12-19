import pytest
import numpy
import FIAT
import ufl
import finat.ufl


@pytest.fixture
def domain():
    cell = ufl.triangle
    return ufl.Mesh(finat.ufl.VectorElement(finat.ufl.FiniteElement("Lagrange", cell, 1)))


def test_extract_subelement_component(domain):
    cell = domain.ufl_cell()
    V = finat.ufl.VectorElement(finat.ufl.FiniteElement("Lagrange", cell, 2))
    Q = finat.ufl.FiniteElement("Lagrange", cell, 1)
    Z = V * Q

    # ufl.FunctionSpace now requires a MeshSequence
    mixed_mesh = ufl.MeshSequence([domain]*len(Z.sub_elements))
    space = ufl.FunctionSpace(mixed_mesh, Z)
    test = ufl.TestFunction(space)

    for i in range(3):
        expr = test[i]
        _, multiindex = expr.ufl_operands
        subindex, _ = Z.extract_subelement_component(multiindex, domain)
        sub_elem = Z.sub_elements[subindex]
        assert sub_elem is (Q if i == 2 else V)


@pytest.mark.parametrize("family", ("Lagrange", "N1curl"))
def test_symmetry(domain, family):
    cell = domain.ufl_cell()
    Q = finat.ufl.FiniteElement(family, cell, 1)
    V = finat.ufl.VectorElement(Q)
    T = finat.ufl.TensorElement(Q)

    mapping = Q.mapping()
    for element in (Q, V, T):
        symmetry = element.symmetry(domain=domain)
        assert isinstance(symmetry, dict)
        assert len(symmetry) == 0

        if mapping == "identity":
            symmetry = element.symmetry()
            assert isinstance(symmetry, dict)
            assert len(symmetry) == 0

    S = finat.ufl.TensorElement(Q, symmetry=True)
    value_size = numpy.prod(Q.reference_value_shape)
    phys_size = numpy.prod(S.pullback.physical_value_shape(S, domain))
    ref_size = numpy.prod(S.reference_value_shape)
    assert phys_size > ref_size
    symmetry_size = (phys_size - ref_size) // value_size

    symmetry = S.symmetry(domain=domain)
    assert isinstance(symmetry, dict)
    assert len(symmetry) == symmetry_size

    if mapping == "identity":
        symmetry = S.symmetry()
        assert isinstance(symmetry, dict)
        assert len(symmetry) == symmetry_size


@pytest.mark.parametrize("cell,degrees", [(ufl.interval, range(1, 5)),
                                          (ufl.triangle, range(1, 7)),
                                          (ufl.tetrahedron, range(1, 5))])
def test_kmv_embedded_superdegree(cell, degrees):
    """The UFL KMV element reports the degree of the FIAT KMV space."""
    ref_el = FIAT.ufc_simplex(cell.topological_dimension)
    for degree in degrees:
        element = finat.ufl.FiniteElement("KMV", cell, degree)
        assert element.embedded_superdegree == FIAT.KongMulderVeldhuizen(ref_el, degree).degree()


@pytest.mark.parametrize("family", ["Real", "DG"])
def test_tensor_product_is_cellwise_constant(family):
    A = finat.ufl.FiniteElement(family, ufl.interval, 0)
    assert finat.ufl.TensorProductElement(A, A).is_cellwise_constant()

    B = finat.ufl.FiniteElement("CG", ufl.interval, 1)
    assert not finat.ufl.TensorProductElement(A, B).is_cellwise_constant()
