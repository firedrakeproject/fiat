# Copyright (C) 2021 Pablo D. Brubeck
#
# This file is part of FIAT (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Written by Pablo D. Brubeck (brubeck@protonmail.com), 2021

import numpy
from FIAT import reference_element, expansions, polynomial_set


def get_lagrange_points(nodes):
    """Extract singleton point for each node."""
    points = []
    for node in nodes:
        pt, = node.get_point_dict()
        points.append(pt)
    return points


def barycentric_interpolation(nodes, wts, dmat, pts, order=0):
    """Evaluates a Lagrange basis on a line reference element
    via the second barycentric interpolation formula. See Berrut and Trefethen (2004)
    https://doi.org/10.1137/S0036144502417715 Eq. (4.2) & (9.4)
    """
    if pts.dtype == object:
        # Do not use barycentric interpolation at unknown points
        phi = numpy.add.outer(-nodes, pts.flatten())
        phis = [wi * numpy.prod(phi[:i], axis=0) * numpy.prod(phi[i+1:], axis=0) for i, wi in enumerate(wts)]
        phi = numpy.asarray(phis)
    else:
        # Use the second barycentric interpolation formula
        phi = numpy.add.outer(-nodes, pts.flatten())
        with numpy.errstate(divide='ignore', invalid='ignore'):
            numpy.reciprocal(phi, out=phi)
            numpy.multiply(phi, wts[:, None], out=phi)
            numpy.multiply(1.0 / numpy.sum(phi, axis=0), phi, out=phi)
        # Replace nan with one
        phi[phi != phi] = 1.0

    phi = phi.reshape(-1, *pts.shape[:-1])
    results = {(0,): phi}
    for r in range(1, order+1):
        phi = numpy.dot(dmat, phi)
        results[(r,)] = phi
    return results


def make_dmat(x):
    """Returns Lagrange differentiation matrix and barycentric weights
    associated with x[j]."""
    dmat = numpy.add.outer(-x, x)
    numpy.fill_diagonal(dmat, 1.0)
    wts = numpy.prod(dmat, axis=0)
    numpy.reciprocal(wts, out=wts)
    numpy.divide(numpy.divide.outer(wts, wts), dmat, out=dmat)
    numpy.fill_diagonal(dmat, dmat.diagonal() - numpy.sum(dmat, axis=0))
    return dmat, wts


class LagrangeLineExpansionSet(expansions.LineExpansionSet):
    """Lagrange polynomial expansion set for given points the line."""
    def __init__(self, ref_el, pts):
        self.points = pts
        self.x = numpy.array(pts, dtype="d").flatten()
        cell_point_map = expansions.compute_cell_point_map(ref_el, pts, unique=False)
        nodes = numpy.arange(len(self.x))
        self.cell_node_map = {cell: nodes[ipts] for cell, ipts in cell_point_map.items()}
        self.dmats = [None for _ in self.cell_node_map]
        self.weights = [None for _ in self.cell_node_map]
        self.nodes = [None for _ in self.cell_node_map]
        for cell, ibfs in self.cell_node_map.items():
            self.nodes[cell] = self.x[ibfs]
            self.dmats[cell], self.weights[cell] = make_dmat(self.nodes[cell])

        self.degree = max(len(wts) for wts in self.weights)-1
        self.recurrence_order = self.degree + 1
        super().__init__(ref_el)
        self.min_degree = self.degree
        self.continuity = None if len(self.x) == sum(len(xk) for xk in self.nodes) else "C0"

    def discontinuous(self) -> "LagrangeLineExpansionSet":
        """Return a discontinuous clone, or ``self`` if already discontinuous."""
        if self.continuity is None:
            return self
        expansion = super().discontinuous()
        expansion.x = numpy.concatenate(self.nodes)
        expansion.points = expansion.x[:, None]
        offsets = numpy.cumsum([0] + [len(pts) for pts in self.nodes])
        expansion.cell_node_map = {cell: numpy.arange(offsets[cell], offsets[cell+1])
                                   for cell in self.cell_node_map}
        return expansion

    def get_num_members(self, n):
        return len(self.points)

    def get_cell_node_map(self, n):
        return self.cell_node_map

    def get_points(self):
        return self.points

    def get_dmats(self, degree, cell=0, grad_degree=None):
        if grad_degree is not None and grad_degree != degree:
            raise NotImplementedError("Lagrange modes depend on the interpolation nodes")
        return [self.dmats[cell].T]

    def get_embedding(self, degree: int, embedded_degree: int) -> list[int]:
        """Reject embedding in this basis."""
        raise NotImplementedError("Lagrange modes depend on the interpolation nodes")

    def get_xmats(self, degree: int, cell: int = 0, origin: numpy.ndarray | None = None) -> numpy.ndarray:
        """Reject coordinate multiplication in this basis."""
        raise NotImplementedError("Coordinate multiplication requires the orthogonal expansion")

    def _tabulate_on_cell(self, n, pts, order=0, cell=0, direction=None):
        return barycentric_interpolation(self.nodes[cell], self.weights[cell], self.dmats[cell], pts, order=order)


class LagrangePolynomialSet(polynomial_set.PolynomialSet):

    def __init__(self, ref_el, pts, shape=()):
        if ref_el.get_shape() != reference_element.LINE:
            raise ValueError("Invalid reference element type.")

        expansion_set = LagrangeLineExpansionSet(ref_el, pts)
        degree = expansion_set.degree
        num_components = numpy.prod(shape, dtype=int)
        num_exp_functions = expansion_set.get_num_members(degree)
        num_members = num_components * num_exp_functions
        embedded_degree = degree

        # set up coefficients
        if shape == ():
            coeffs = numpy.eye(num_members, dtype="d")
        else:
            coeffs_shape = (num_members, *shape, num_exp_functions)
            coeffs = numpy.zeros(coeffs_shape, "d")
            cur = 0
            exp_bf = range(num_exp_functions)
            for idx in numpy.ndindex(shape):
                cur_bf = range(cur, cur+num_exp_functions)
                coeffs[(cur_bf, *idx, exp_bf)] = 1.0
                cur += num_exp_functions

        super().__init__(ref_el, degree, embedded_degree, expansion_set, coeffs)
