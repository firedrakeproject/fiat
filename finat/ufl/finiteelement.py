"""This module defines the UFL finite element classes."""
# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file was originally part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Kristian B. Oelgaard
# Modified by Marie E. Rognes 2010, 2012
# Modified by Anders Logg 2014
# Modified by Massimiliano Leoni, 2016
# Modified by Matthew Scroggs, 2023

from itertools import product

from ufl.cell import TensorProductCell, as_cell
from finat.ufl.elementlist import canonical_element_description, simplices
from finat.ufl.finiteelementbase import FiniteElementBase
from ufl.utils.formatting import istr


class FiniteElement(FiniteElementBase):
    """The basic finite element class for all simple finite elements."""
    # TODO: Move these to base?
    __slots__ = ("_short_name", "_sobolev_space",
                 "_mapping", "_variant", "_repr")

    def __new__(cls,
                family,
                cell=None,
                degree=None,
                form_degree=None,
                quad_scheme=None,
                variant=None):
        """Intercepts construction to expand CG, DG, RTCE and RTCF spaces on TensorProductCells."""
        if cell is not None:
            cell = as_cell(cell)

        if isinstance(cell, TensorProductCell):
            # Delay import to avoid circular dependency at module load time
            from finat.ufl.enrichedelement import EnrichedElement
            from finat.ufl.hdivcurl import HCurlElement as HCurl
            from finat.ufl.hdivcurl import HDivElement as HDiv
            from finat.ufl.tensorproductelement import TensorProductElement

            family, short_name, degree, reference_value_shape, sobolev_space, mapping, embedded_degree = \
                canonical_element_description(family, cell, degree, form_degree)

            if family in {"RTCE", "RTCF", "NCE", "NCF"}:
                dim = 2 if family in {"RTCE", "RTCF"} else 3
                cells = tuple(c.cellname for c in cell.sub_cells)
                extruded = dim == 3 and cells in {("triangle", "interval"), ("quadrilateral", "interval")}
                if cells != ("interval",) * dim and not extruded:
                    raise ValueError(f"{family} is not defined on {cell}.")

                Ic = FiniteElement("CG", "interval", degree, variant=variant)
                Id = FiniteElement("DG", "interval", degree - 1, variant=variant)
                wrapper = HCurl if family in {"RTCE", "NCE"} else HDiv
                if not extruded:
                    # Sum the products of interval forms of total degree k.
                    k = 1 if wrapper is HCurl else dim - 1
                    forms = (Ic, Id)
                    return EnrichedElement(*(
                        wrapper(TensorProductElement(*(forms[i] for i in ks), cell=cell))
                        for ks in product((0, 1), repeat=dim) if sum(ks) == k
                    ))

                cell_h, _ = cell.sub_cells
                if family == "NCF":
                    vector_h = FiniteElement("RT" if cell_h.is_simplex else "RTCF", cell_h, degree, variant=variant)
                    scalar_h = FiniteElement("DG" if cell_h.is_simplex else "DQ", cell_h, degree - 1, variant=variant)
                    return EnrichedElement(wrapper(TensorProductElement(vector_h, Id, cell=cell)),
                                           wrapper(TensorProductElement(scalar_h, Ic, cell=cell)))

                scalar_h = FiniteElement("CG" if cell_h.is_simplex else "Q", cell_h, degree, variant=variant)
                vector_h = FiniteElement("N1curl" if cell_h.is_simplex else "RTCE", cell_h, degree, variant=variant)
                return EnrichedElement(wrapper(TensorProductElement(scalar_h, Id, cell=cell)),
                                       wrapper(TensorProductElement(vector_h, Ic, cell=cell)))

            elif family in {"Q", "Bernstein"}:
                if family == "Q":
                    family = "CG"
                return TensorProductElement(*[FiniteElement(family, c, degree, variant=variant)
                                              for c in cell.sub_cells],
                                            cell=cell)

            elif family == "DQ":
                def dq_family(cell):
                    """Doc."""
                    return "DG" if cell.cellname in simplices else "DQ"
                return TensorProductElement(*[FiniteElement(dq_family(c), c, degree, variant=variant)
                                              for c in cell.sub_cells],
                                            cell=cell)

            elif family == "DQ L2":
                def dq_family_l2(cell):
                    """Doc."""
                    return "DG L2" if cell.cellname in simplices else "DQ L2"
                return TensorProductElement(*[FiniteElement(dq_family_l2(c), c, degree, variant=variant)
                                              for c in cell.sub_cells],
                                            cell=cell)

            elif family == "Real":
                return TensorProductElement(*[FiniteElement("Real", c, degree, variant=variant)
                                              for c in cell.sub_cells],
                                            cell=cell)

        return super().__new__(cls)

    def __init__(self,
                 family,
                 cell=None,
                 degree=None,
                 form_degree=None,
                 quad_scheme=None,
                 variant=None):
        """Create finite element.

        :arg family: The finite element family
        :arg cell: The geometric cell
        :arg degree: The polynomial degree (optional)
        :arg form_degree: The form degree (FEEC notation, used when field is
            viewed as k-form)
        :arg quad_scheme: The quadrature scheme (optional)
        :arg variant: Hint for the local basis function variant (optional)

        """
        # Note: Unfortunately, dolfin sometimes passes None for
        # cell. Until this is fixed, allow it:
        if cell is not None:
            cell = as_cell(cell)

        (
            family, short_name, degree, reference_value_shape, sobolev_space, mapping, embedded_degree
        ) = canonical_element_description(family, cell, degree, form_degree)

        # TODO: Move these to base? Might be better to instead
        # simplify base though.
        self._sobolev_space = sobolev_space
        self._mapping = mapping
        self._short_name = short_name or family
        self._variant = variant
        self._embedded_degree = embedded_degree

        # Type check variant
        if variant is not None and not isinstance(variant, str):
            raise ValueError("Illegal variant: must be string or None")

        # Initialize element data
        FiniteElementBase.__init__(self, family, cell, degree, quad_scheme,
                                   reference_value_shape)

        # Cache repr string
        qs = self.quadrature_scheme()
        if qs is None:
            quad_str = ""
        else:
            quad_str = ", quad_scheme=%s" % repr(qs)
        v = self.variant()
        if v is None:
            var_str = ""
        else:
            var_str = ", variant=%s" % repr(v)
        self._repr = "FiniteElement(%s, %s, %s%s%s)" % (
            repr(self.family()), repr(self.cell), repr(self.degree()), quad_str, var_str)
        assert '"' not in self._repr

    def __repr__(self):
        """Format as string for evaluation as Python object."""
        return self._repr

    def _is_globally_constant(self):
        """Doc."""
        return self.family() == "Real"

    def _is_linear(self):
        """Doc."""
        return self.family() == "Lagrange" and self.degree() == 1

    def mapping(self):
        """Return the mapping type for this element ."""
        return self._mapping

    @property
    def sobolev_space(self):
        """Return the underlying Sobolev space."""
        return self._sobolev_space

    def variant(self):
        """Return the variant used to initialise the element."""
        return self._variant

    def reconstruct(self, family=None, cell=None, degree=None, quad_scheme=None, variant=None):
        """Construct a new FiniteElement object with some properties replaced with new values."""
        if family is None:
            family = self.family()
        if cell is None:
            cell = self.cell
        if degree is None:
            degree = self.degree()
        if quad_scheme is None:
            quad_scheme = self.quadrature_scheme()
        if variant is None:
            variant = self.variant()
        return FiniteElement(family, cell, degree, quad_scheme=quad_scheme, variant=variant)

    def __str__(self):
        """Format as string for pretty printing."""
        qs = self.quadrature_scheme()
        qs = "" if qs is None else "(%s)" % qs
        v = self.variant()
        v = "" if v is None else "(%s)" % v
        return "<%s%s%s%s on a %s>" % (self._short_name, istr(self.degree()),
                                       qs, v, self.cell)

    def shortstr(self):
        """Format as string for pretty printing."""
        return f"{self._short_name}{istr(self.degree())}({self.quadrature_scheme()},{istr(self.variant())})"

    def __getnewargs__(self):
        """Return the arguments which pickle needs to recreate the object."""
        return (self.family(),
                self.cell,
                self.degree(),
                None,
                self.quadrature_scheme(),
                self.variant())

    @property
    def embedded_subdegree(self):
        """Return embedded subdegree."""
        subdegree = self.degree()
        if not isinstance(subdegree, int):
            subdegree = min(subdegree)
        if isinstance(self._embedded_degree, int):
            subdegree = min(subdegree, self._embedded_degree)
        return subdegree

    @property
    def embedded_superdegree(self):
        """Return embedded superdegree."""
        superdegree = self.degree()
        if not isinstance(superdegree, int):
            superdegree = max(superdegree)
        if isinstance(self._embedded_degree, int):
            superdegree = max(superdegree, self._embedded_degree)
        return superdegree
