import numpy
import pytest
import scipy.sparse

from FIAT import Bernstein, IntegratedLegendre, Legendre
from FIAT.bernstein import BernsteinExpansionSet
from FIAT.expansions import ExpansionSet
from FIAT.macro import AlfeldSplit
from FIAT.reference_element import default_simplex, ufc_simplex


def make_expansion_set(cell, family):
    if family == "bernstein":
        return BernsteinExpansionSet(cell)
    return ExpansionSet(cell, variant=family)


def reconstruct(tabulation, n, eta):
    """Evaluate the lattice functions from their factors on the full grid."""
    sd = len(eta)
    lattice = [i for i in numpy.ndindex((n + 1,) * sd) if sum(i) <= n]
    shape = tuple(len(x) for x in eta)
    result = {}
    for alpha, terms in tabulation.terms.items():
        b = numpy.zeros((len(lattice), *shape))
        for c, k in terms:
            for r, i in enumerate(lattice):
                m = numpy.cumsum((0, *i[:-1]))
                product = numpy.ones(shape)
                for t in range(sd):
                    factor = tabulation.factors[t][k[t]][m[t], i[t]]
                    axis = tabulation.axes[t]
                    product = product * factor.reshape([-1 if u == axis else 1 for u in range(sd)])
                b[r] += c * product
        result[alpha] = b.reshape(len(lattice), -1)
    return result


def collapsed_points(cell, eta):
    """Map the grid of collapsed coordinates to points on the cell."""
    sd = len(eta)
    grids = numpy.meshgrid(*eta, indexing="ij")
    barycentric = [numpy.ones_like(grids[0])]
    for q in range(sd):
        barycentric.append(grids[q] * numpy.prod([1 - grids[u] for u in range(q + 1, sd)], axis=0))
    barycentric[0] = barycentric[0] - sum(barycentric[1:])
    barycentric = numpy.stack([x.ravel() for x in barycentric], axis=-1)
    return barycentric @ numpy.array(cell.get_vertices())


@pytest.mark.parametrize("family", [None, "bubble", "dual", "bernstein"])
@pytest.mark.parametrize("degree", [0, 1, 4])
@pytest.mark.parametrize("cell", [ufc_simplex(1), ufc_simplex(2), ufc_simplex(3),
                                  default_simplex(2), default_simplex(3)])
def test_duffy_reconstruction(cell, degree, family):
    if family == "bubble" and degree == 0:
        pytest.skip("Bubble expansion sets require a positive degree")
    expansion_set = make_expansion_set(cell, family)
    sd = cell.get_spatial_dimension()
    # Unequal point counts per axis, including the collapsed vertices and edges at eta = 1
    eta = tuple(numpy.linspace(0, 1, 3 + q) for q in range(sd))
    tabulation = expansion_set.tabulate_duffy(degree, eta, order=1)

    M = expansion_set.get_duffy_map(degree)
    lattice = reconstruct(tabulation, degree, eta)
    expected = expansion_set._tabulate(degree, collapsed_points(cell, eta), order=1)
    assert lattice.keys() == expected.keys()
    for alpha in expected:
        assert numpy.allclose(M @ lattice[alpha], expected[alpha], rtol=1E-12, atol=1E-12)


@pytest.mark.parametrize("family", [None, "bubble", "bernstein"])
@pytest.mark.parametrize("sd", [1, 2, 3])
def test_duffy_padding(sd, family):
    degree = 3
    expansion_set = make_expansion_set(ufc_simplex(sd), family)
    eta = tuple(numpy.linspace(0, 1, 4) for q in range(sd))
    tabulation = expansion_set.tabulate_duffy(degree, eta, order=1)
    for factors in tabulation.factors:
        for factor in factors:
            m, i = numpy.indices(factor.shape[:2])
            assert not factor[m + i > degree].any()


@pytest.mark.parametrize("sd", [1, 2, 3])
def test_duffy_map_structure(sd):
    degree = 4
    cell = ufc_simplex(sd)
    M = ExpansionSet(cell).get_duffy_map(degree).toarray()
    assert numpy.array_equal(M @ M.T, numpy.eye(len(M)))
    M = BernsteinExpansionSet(cell).get_duffy_map(degree).toarray()
    assert numpy.array_equal(M, numpy.eye(len(M)))


@pytest.mark.parametrize("element, width", [(Legendre, lambda sd: 1),
                                            (Bernstein, lambda sd: 1),
                                            (IntegratedLegendre, lambda sd: sd + 1)])
@pytest.mark.parametrize("sd", [1, 2, 3])
def test_duffy_element_map(sd, element, width):
    """The lattice functions b map to the element basis as phi = C b, with C sparse."""
    degree = 4
    cell = ufc_simplex(sd)
    fe = element(cell, degree)
    poly_set = fe.get_nodal_basis()
    expansion_set = poly_set.get_expansion_set()
    C = scipy.sparse.csr_array(poly_set.get_coeffs()) @ expansion_set.get_duffy_map(degree)
    assert max(numpy.diff(C.indptr)) == width(sd)

    eta = tuple(numpy.linspace(0, 1, 3 + q) for q in range(sd))
    lattice = reconstruct(expansion_set.tabulate_duffy(degree, eta, order=1), degree, eta)
    expected = fe.tabulate(1, collapsed_points(cell, eta))
    for alpha in expected:
        assert numpy.allclose(C @ lattice[alpha], expected[alpha], rtol=1E-12, atol=1E-12)


def test_duffy_order():
    expansion_set = ExpansionSet(ufc_simplex(2))
    eta = (numpy.linspace(0, 1, 3),) * 2
    with pytest.raises(ValueError):
        expansion_set.tabulate_duffy(2, eta, order=-1)
    with pytest.raises(NotImplementedError):
        expansion_set.tabulate_duffy(2, eta, order=2)
    with pytest.raises(ValueError):
        expansion_set.tabulate_duffy(2, eta[:1])


def test_duffy_macrocell():
    expansion_set = ExpansionSet(AlfeldSplit(ufc_simplex(2)))
    eta = (numpy.linspace(0, 1, 3),) * 2
    with pytest.raises(NotImplementedError):
        expansion_set.tabulate_duffy(2, eta)
