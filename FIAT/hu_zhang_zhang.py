# Copyright (C) 2026 Pablo D. Brubeck
# SPDX-License-Identifier: LGPL-3.0-or-later

# The extended element includes 8 constraints on the tangential components of
# the curl.  The constraints are numbered last and used in the transformation
# theory.

r"""The Hu-Zhang-Zhang H(grad curl) element on the Alfeld tetrahedron.

This follows the notation of Hu, Zhang, and Zhang, "A family of finite element
Stokes complexes in three dimensions", arXiv:2008.03793, with the local complex

.. math::

    P_r \xrightarrow{\nabla} V^{r-1,k+1} \xrightarrow{\nabla\times}
    \Sigma^{k,+} \xrightarrow{\nabla\cdot} P_{k-1}.

Only the case :math:`r=k` is implemented.
"""

import numpy

from FIAT.bernardi_raugel import BernardiRaugelDualSet
from FIAT.bernstein import BernsteinExpansionSet, BernsteinPolynomialSet
from FIAT.dual_set import DualSet
from FIAT.finite_element import CiarletElement
from FIAT.functional import FrobeniusIntegralMoment, IntegralMomentOfCurl, PointCurlComponent
from FIAT.fu_guzman_neilan import PoincareSpace, poincare_curl
from FIAT.guzman_neilan import GuzmanNeilanSpace, inner
from FIAT.nedelec import Nedelec
from FIAT.polynomial_set import ONPolynomialSet, PolynomialSet, grad, spanning_basis
from FIAT.quadrature import FacetQuadratureRule
from FIAT.quadrature_schemes import create_quadrature
from FIAT.reference_element import TETRAHEDRON


def corrected_poincare_curl(V):
    r"""Apply the Poincare operator with a conforming tangential trace to a space.

    The operator is :math:`\tilde\kappa g = \kappa g - \psi`, where
    :math:`\kappa` is the Poincare operator about the barycenter, and
    :math:`\psi = \nabla\varphi` is the curl-free correction of Hu, Zhang, and
    Zhang, with :math:`\varphi` a sum of bubbles of one degree above :math:`\kappa g`.
    It is defined by the degrees of freedom of :math:`\nabla P_{m+1}`, that is

    .. math::

        \int_S (\tilde\kappa g - \gamma) \cdot (x - x_S)\, q \,\mathrm{d}S = 0,
        \qquad q \in P_{m - \dim S}(S),

    for each entity :math:`S` of positive dimension with barycenter :math:`x_S`,
    where :math:`\gamma` is the lowest order Nedelec interpolant of :math:`\kappa g`.

    Since :math:`\tilde\kappa g - \gamma` has vanishing edge moments, the tangential
    trace on :math:`S` only depends on the lowest order moments on its edges and on
    the normal component of the curl on :math:`S`.
    """
    ref_complex = V.get_reference_element()
    ref_el = ref_complex.get_parent()
    sd = ref_el.get_spatial_dimension()
    top = ref_el.get_topology()
    vertices = numpy.array(ref_el.get_vertices())

    kappa = poincare_curl(V)
    degree = kappa.degree + 1
    # Use a single polynomial on the unsplit tetrahedron for the correction potential.
    P = BernsteinPolynomialSet(ref_complex, degree, order=degree)
    # Require the potential to vanish at the vertices.
    values = P.tabulate(vertices)[(0,) * sd]
    dP = grad(P.recombine(spanning_basis(values.T, nullspace=True)))

    # The Nedelec nodes must integrate the degree of the Poincare operator exactly
    nedelec = Nedelec(ref_el, 1, variant=f"integral({kappa.degree})")
    riesz = nedelec.get_dual_set().to_riesz(kappa)
    edge_moments = numpy.tensordot(riesz, kappa.get_coeffs(), axes=((1, 2), (1, 2)))

    lhs = []
    rhs = []
    for dim in range(1, sd + 1):
        ref_entity = ref_el if dim == sd else ref_el.construct_subelement(dim)
        rule = create_quadrature(ref_complex if dim == sd else ref_entity, 2 * degree - 2)
        q = ONPolynomialSet(ref_entity, degree - 1 - dim).tabulate(rule.get_points())[(0,) * dim]
        for entity in sorted(top[dim]):
            Q = rule if dim == sd else FacetQuadratureRule(ref_el, dim, entity, rule)
            qpts, qwts = Q.get_points(), Q.get_weights()
            x = qpts - numpy.mean(vertices[list(top[dim][entity])], axis=0)
            test = q[:, None] * x.T
            gamma = numpy.tensordot(edge_moments.T, nedelec.tabulate(0, qpts)[(0,) * sd], axes=1)
            lhs.append(inner(test, dP.tabulate(qpts)[(0,) * sd], qwts))
            rhs.append(inner(test, kappa.tabulate(qpts)[(0,) * sd] - gamma, qwts))

    coeffs = numpy.linalg.solve(numpy.concatenate(lhs), numpy.concatenate(rhs))
    psi = dP.recombine(coeffs.T)

    return PolynomialSet(ref_complex, kappa.degree, kappa.degree, kappa.get_expansion_set(),
                         kappa.get_coeffs() - psi.get_coeffs())


def HuZhangZhangSpace(ref_el, k=1):
    r"""Build the extended H(grad curl) space with :math:`r=k`.

    The space is

    .. math::

        V^{k-1,k+1} = \nabla P_k \oplus \tilde\kappa (GN \cap \ker \operatorname{div}),

    where :math:`GN` is the extended Guzman-Neilan space of order :math:`k`, and
    :math:`\tilde\kappa` is given by :func:`corrected_poincare_curl`.

    Parameters
    ----------
    ref_el : Cell
        A tetrahedron.
    k : int
        The degree of the complete polynomials in the curl, which must be 1 or 2.

    Returns
    -------
    PolynomialSet
        The extended space on the Alfeld split, with dimension 26 for
        :math:`k=1` and 50 for :math:`k=2`.
    """
    if ref_el.get_shape() != TETRAHEDRON:
        raise ValueError("H(grad curl) is only defined on tetrahedra")
    GN = GuzmanNeilanSpace(ref_el, k, expansion_set=BernsteinExpansionSet)
    # Restrict P_k on the unsplit tetrahedron to each cell of the Alfeld split.
    P = BernsteinPolynomialSet(GN.get_reference_element(), k, order=k)
    pressure = BernsteinPolynomialSet(ref_el, k - 1)
    return PoincareSpace(P, GN, pressure, GN.degree + 1, poincare=corrected_poincare_curl)


class HuZhangZhangDualSet(DualSet):
    """The curl at vertices and edge dofs, augmented by constraints.

    The edge dofs are moments of the tangential component, and the curl at
    interior lattice points.  The constraints are the tangential Guzman-Neilan
    constraints pulled back through the curl.

    Parameters
    ----------
    ref_el : Cell
        A tetrahedron.
    k : int
        The degree of the complete polynomials in the curl, which must be 1 or 2.
    """

    def __init__(self, ref_el, k=1):
        sd = ref_el.get_spatial_dimension()
        top = ref_el.get_topology()
        entity_ids = {dim: {entity: [] for entity in top[dim]} for dim in top}
        nodes = []

        # Vertex dofs: the curl
        for v in sorted(top[0]):
            cur = len(nodes)
            x, = ref_el.make_points(0, v, 4)
            nodes.extend(PointCurlComponent(ref_el, c, x) for c in range(sd))
            entity_ids[0][v].extend(range(cur, len(nodes)))

        # Edge dofs: tangential moments and the curl at interior lattice points
        ref_edge = ref_el.construct_subelement(1)
        Q_edge = create_quadrature(ref_edge, 4 + k - 1)
        moments = ONPolynomialSet(ref_edge, k - 1).tabulate(Q_edge.get_points())[(0,)]
        for e in sorted(top[1]):
            cur = len(nodes)
            Q = FacetQuadratureRule(ref_el, 1, e, Q_edge, avg=True)
            t = ref_el.compute_edge_tangent(e)
            nodes.extend(FrobeniusIntegralMoment(ref_el, Q, numpy.outer(t, phi)) for phi in moments)
            nodes.extend(PointCurlComponent(ref_el, c, x)
                         for x in ref_el.make_points(1, e, k) for c in range(sd))
            entity_ids[1][e].extend(range(cur, len(nodes)))

        # Constraint dofs: tangential GN constraints on the curl
        gn = BernardiRaugelDualSet(ref_el, k, degree=3)
        for face in sorted(top[2]):
            cur = len(nodes)
            # Skip the normal moment, which comes first
            for i in gn.entity_ids[2][face][1:]:
                node = gn.nodes[i]
                nodes.append(IntegralMomentOfCurl(ref_el, node.Q, node.f_at_qpts))
            entity_ids[2][face].extend(range(cur, len(nodes)))

        super().__init__(nodes, ref_el, entity_ids)


class HuZhangZhang(CiarletElement):
    r"""The extended Hu-Zhang-Zhang H(grad curl) tetrahedron.

    This is the space :math:`V^{r-1,k+1}` with :math:`r=k`, which contains
    complete polynomials of degree :math:`\min(r-1, k+1)`.

    The first basis functions form the element, with 18 for :math:`k=1` and 42
    for :math:`k=2`: the curl at each vertex, and on each edge the tangential
    moments and the curl at interior lattice points.  The remaining 8 nodes
    constrain the tangential components of the curl on faces, and support
    physical basis transformations.

    Parameters
    ----------
    ref_el : Cell
        A tetrahedron.
    k : int
        The degree of the complete polynomials in the curl, which must be 1 or 2.
    """

    def __init__(self, ref_el, k=1):
        if k not in {1, 2}:
            raise ValueError(f"{type(self).__name__} is only implemented for k = 1 or 2")
        poly_set = HuZhangZhangSpace(ref_el, k)
        dual = HuZhangZhangDualSet(ref_el, k)
        super().__init__(poly_set, dual, poly_set.degree, formdegree=1, mapping="covariant piola")
