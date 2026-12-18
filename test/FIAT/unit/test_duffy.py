from functools import reduce

import numpy
import pytest
import scipy.sparse

from FIAT import Bernstein, IntegratedLegendre, Legendre
from FIAT.bernstein import BernsteinExpansionSet
from FIAT.expansions import DubinerAxisExpansionSet, ExpansionSet
from FIAT.reference_element import Simplex, default_simplex, ufc_simplex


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
@pytest.mark.parametrize("degree", [0, 1, 4, 6])
@pytest.mark.parametrize("cell", [ufc_simplex(1), ufc_simplex(2), ufc_simplex(3),
                                  default_simplex(2), default_simplex(3)])
def test_duffy_reconstruction(cell: Simplex, degree: int, family: str | None) -> None:
    if family == "bubble" and degree == 0:
        pytest.skip("Bubble expansion sets require a positive degree")
    expansion = BernsteinExpansionSet(cell) if family == "bernstein" else ExpansionSet(cell, variant=family)
    interval = ufc_simplex(1)
    sd = cell.get_spatial_dimension()
    eta = tuple(numpy.linspace(0, 1, 3 + q) for q in range(sd))
    directions = range(sd)[::-1] if family == "bernstein" else range(sd)
    lattice = []
    for index in numpy.ndindex((degree + 1,) * sd):
        if sum(index) > degree:
            continue
        factors = [None] * sd
        for t, j in enumerate(directions):
            x = eta[j]
            i, m = index[t], sum(index[:t])
            if family == "bernstein":
                factor = BernsteinExpansionSet(interval).tabulate(degree-m, x[:, None])[i]
            else:
                scale = expansion.get_scale(degree) if t == 0 else 1.0
                dubiner = DubinerAxisExpansionSet(interval, t, m, family, scale)
                factor = (1-x)**m * dubiner.tabulate(degree-m, x[:, None])[i]
            factors[j] = factor
        lattice.append(reduce(numpy.multiply.outer, factors).ravel())

    expected = expansion.tabulate(degree, collapsed_points(cell, eta))
    assert numpy.allclose(expansion.get_duffy_map(degree) @ lattice, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("variant", [None, "bubble", "dual"])
@pytest.mark.parametrize("axis_shift, degree_shift", [(0, 0), (1, 0), (1, 2), (2, 3)])
def test_dubiner_axis_derivatives(axis_shift: int, degree_shift: int, variant: str | None) -> None:
    dubiner = DubinerAxisExpansionSet(ufc_simplex(1), axis_shift, degree_shift, variant)
    x = numpy.linspace(0, 1, 5)
    values, gradients = dubiner.tabulate_jet(4, x[:, None], order=1)
    for h, dh in zip(values, gradients[..., 0]):
        polynomial = numpy.polynomial.Polynomial.fit(x, h, deg=4)
        numpy.testing.assert_allclose(dh, polynomial.deriv()(x), atol=2e-12)


@pytest.mark.parametrize("variant", [None, "bubble", "dual"])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_dubiner_constant_mode(axis, variant):
    expansion = DubinerAxisExpansionSet(ufc_simplex(1), axis, 0, variant)
    points = numpy.array([[0.5]])
    numpy.testing.assert_allclose(expansion.tabulate(0, points), expansion.tabulate(1, points)[:1])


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
@pytest.mark.parametrize("degree", [4, 6])
@pytest.mark.parametrize("sd", [1, 2, 3])
def test_duffy_element_map(sd, degree, element, width):
    """The lattice functions b map to the element basis as phi = C b, with C sparse."""
    cell = ufc_simplex(sd)
    fe = element(cell, degree)
    poly_set = fe.get_nodal_basis()
    expansion_set = poly_set.get_expansion_set()
    C = scipy.sparse.csr_array(poly_set.get_coeffs()) @ expansion_set.get_duffy_map(degree)
    assert max(numpy.diff(C.indptr)) == width(sd)
