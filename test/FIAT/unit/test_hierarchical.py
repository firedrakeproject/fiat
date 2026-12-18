# Copyright (C) 2016 Imperial College London and others
#
# This file is part of FIAT.
#
# FIAT is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# FIAT is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with FIAT. If not, see <http://www.gnu.org/licenses/>.
#
# Authors:
#
# Pablo Brubeck

import pytest
import numpy as np

from FIAT import IntegratedLegendre, Lagrange, Legendre, make_quadrature, ufc_simplex
from FIAT.finite_element import CiarletElement
from FIAT.hierarchical import LegendreDual
from FIAT.polynomial_set import ONPolynomialSet


@pytest.mark.parametrize("dim", range(1, 4))
def test_integrated_legendre_degree_one_matches_lagrange(dim):
    """Ensure that degree-one hierarchical basis functions are hat functions."""
    ref_el = ufc_simplex(dim)
    points = np.array(ref_el.vertices)
    integrated_legendre = IntegratedLegendre(ref_el, 1)
    lagrange = Lagrange(ref_el, 1)

    np.testing.assert_allclose(
        integrated_legendre.tabulate(0, points)[(0,) * dim],
        lagrange.tabulate(0, points)[(0,) * dim],
    )


@pytest.mark.parametrize("dim, family, degree", [(dim, f, degree - 1 if f == "DG" else degree)
                                                 for f in ("CG", "DG")
                                                 for dim in range(1, 4)
                                                 for degree in range(1, 7)])
def test_hierarchical_basis_values(dim, family, degree):
    """Ensure that integrating a simple monomial produces the expected results."""
    s = ufc_simplex(dim)
    q = make_quadrature(s, degree+1)
    if family == "CG":
        fe = IntegratedLegendre(s, degree)
    else:
        fe = Legendre(s, degree)
    tab = fe.tabulate(0, q.pts)[(0,)*dim]

    for test_degree in range(degree + 1):
        v = lambda x: sum(x)**test_degree
        raw_coefs = [n(v) for n in fe.dual.nodes]
        dual_coeffs = fe.dual.get_coeffs()
        coeffs = raw_coefs if dual_coeffs is None else np.dot(dual_coeffs, raw_coefs)
        integral = np.dot(coeffs, np.dot(tab, q.wts))
        reference = q.integrate(v)
        assert np.allclose(integral, reference, rtol=1e-14)


@pytest.mark.parametrize("family, degree", [(f, degree - 1 if f == "DG" else degree)
                                            for f in ("CG", "DG")
                                            for degree in range(1, 7)])
def test_hierarchical_sparsity(family, degree):
    s = ufc_simplex(1)
    q = make_quadrature(s, degree+1)
    if family == "CG":
        fe = IntegratedLegendre(s, degree)
        expected = [5 * min(degree, 3) + 3 * max(0, degree-3) - 1, degree + 3]
    else:
        fe = Legendre(s, degree)
        expected = [degree + 1]

    nnz = lambda A: A.size - np.sum(np.isclose(A, 0.0E0, rtol=1E-14))
    moments = lambda v, u: np.dot(np.multiply(v, q.get_weights()), u.T)
    tab = fe.tabulate(len(expected)-1, q.get_points())
    for k, ennz in enumerate(expected):
        A = sum(moments(tab[alpha], tab[alpha]) for alpha in tab if sum(alpha) == k)
        assert nnz(A) == ennz


@pytest.mark.parametrize("dim", range(1, 4))
@pytest.mark.parametrize("degree", [1, 4])
def test_legendre_nodal_basis(dim, degree):
    """The members of the expansion set are the nodal basis of the Legendre element."""
    s = ufc_simplex(dim)
    fe = Legendre(s, degree)
    coeffs = fe.get_nodal_basis().get_coeffs()
    assert np.array_equal(coeffs, np.eye(len(coeffs)))

    reference = CiarletElement(ONPolynomialSet(s, degree), LegendreDual(s, degree), degree)
    points = make_quadrature(s, degree + 1).get_points()
    expected = reference.tabulate(1, points)
    result = fe.tabulate(1, points)
    for alpha in expected:
        assert np.allclose(result[alpha], expected[alpha], rtol=1E-12, atol=1E-12)


@pytest.mark.parametrize("family", [Legendre, IntegratedLegendre])
@pytest.mark.parametrize("dim", range(1, 4))
def test_hierarchical_unisolvence(family, dim):
    """The nodes are dual to the basis."""
    fe = family(ufc_simplex(dim), 4)
    poly_set = fe.get_nodal_basis()
    riesz = fe.get_dual_set().to_riesz(poly_set)
    V = np.dot(riesz.reshape(len(riesz), -1), poly_set.get_coeffs().reshape(len(poly_set), -1).T)
    assert np.allclose(V, np.eye(len(V)), rtol=1E-12, atol=1E-12)


if __name__ == '__main__':
    import os
    pytest.main(os.path.abspath(__file__))
