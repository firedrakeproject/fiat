from functools import reduce

from FIAT.hdivcurl import Hdiv, Hcurl

import gem
from gem.utils import cached_property
from finat.finiteelementbase import FiniteElementBase
from finat.tensor_product import TensorProductElement


class WrapperElementBase(FiniteElementBase):
    """Common base class for H(div) and H(curl) element wrappers."""

    def __init__(self, wrappee, transform):
        super().__init__()
        self.wrappee = wrappee
        """An appropriate tensor product FInAT element whose basis
        functions are mapped to produce an H(div) or H(curl)
        conforming element."""

        self.transform = transform
        """A transformation applied on the scalar/vector values of the
        wrapped element to produce an H(div) or H(curl) conforming
        element.  Takes the wrapped value and the value index of the
        result, and returns the component that index selects."""

    @property
    def needs_coordinate_mapping(self):
        return self.wrappee.needs_coordinate_mapping

    @property
    def cell(self):
        return self.wrappee.cell

    @property
    def complex(self):
        return self.wrappee.complex

    @property
    def degree(self):
        return self.wrappee.degree

    def entity_dofs(self):
        return self.wrappee.entity_dofs()

    @property
    def entity_permutations(self):
        return self.wrappee.entity_permutations

    def entity_closure_dofs(self):
        return self.wrappee.entity_closure_dofs()

    def entity_support_dofs(self):
        return self.wrappee.entity_support_dofs()

    def space_dimension(self):
        return self.wrappee.space_dimension()

    @property
    def index_shape(self):
        return self.wrappee.index_shape

    @property
    def value_shape(self):
        return (self.cell.get_spatial_dimension(),)

    def _transform_evaluation(self, core_eval):
        beta = self.get_indices()
        zeta = self.get_value_indices()
        z, = zeta

        def promote(table):
            v = gem.partial_indexed(table, beta)
            return gem.ComponentTensor(self.transform(v, z), beta + zeta)

        return {alpha: promote(table)
                for alpha, table in core_eval.items()}

    def basis_evaluation(self, order, ps, entity=None, coordinate_mapping=None):
        core_eval = self.wrappee.basis_evaluation(order, ps, entity, coordinate_mapping=coordinate_mapping)
        return self._transform_evaluation(core_eval)

    def point_evaluation(self, order, refcoords, entity=None, coordinate_mapping=None):
        core_eval = self.wrappee.point_evaluation(order, refcoords, entity, coordinate_mapping)
        return self._transform_evaluation(core_eval)

    @property
    def dual_basis(self):
        Q, x = self.wrappee.dual_basis
        beta = self.get_indices()
        zeta = self.get_value_indices()
        z, = zeta
        # Index out the basis indices from wrapee's Q, to get
        # something of wrappee.value_shape, then promote to new shape
        # with the same transform as done for basis evaluation
        Q = self.transform(gem.partial_indexed(Q, beta), z)
        # Finally wrap up Q in shape again (now with some extra
        # value_shape indices)
        return gem.ComponentTensor(Q, beta + zeta), x


class HDivElement(WrapperElementBase):
    """H(div) wrapper element for tensor product elements."""

    def __init__(self, wrappee):
        assert isinstance(wrappee, TensorProductElement)
        if any(fe.formdegree is None for fe in wrappee.factors):
            raise ValueError("Form degree of subelement is None, cannot H(div)!")

        formdegree = sum(fe.formdegree for fe in wrappee.factors)
        if formdegree != wrappee.cell.get_spatial_dimension() - 1:
            raise ValueError("H(div) requires (n-1)-form element!")

        transform = select_vector_transformer(wrappee, self.mapping)
        super().__init__(wrappee, transform)

    @property
    def formdegree(self):
        return self.cell.get_spatial_dimension() - 1

    @cached_property
    def fiat_equivalent(self):
        return Hdiv(self.wrappee.fiat_equivalent)

    @property
    def mapping(self):
        return "contravariant piola"


class HCurlElement(WrapperElementBase):
    """H(curl) wrapper element for tensor product elements."""

    def __init__(self, wrappee):
        assert isinstance(wrappee, TensorProductElement)
        if any(fe.formdegree is None for fe in wrappee.factors):
            raise ValueError("Form degree of subelement is None, cannot H(curl)!")

        formdegree = sum(fe.formdegree for fe in wrappee.factors)
        if formdegree != 1:
            raise ValueError("H(curl) requires 1-form element!")

        transform = select_vector_transformer(wrappee, self.mapping)
        super().__init__(wrappee, transform)

    @property
    def formdegree(self):
        return 1

    @cached_property
    def fiat_equivalent(self):
        return Hcurl(self.wrappee.fiat_equivalent)

    @property
    def mapping(self):
        return "covariant piola"


def select_component(zeta, components, offset=0):
    """Select one component of a vector with the vector's value index.

    :arg zeta: the value index of the vector
    :arg components: the scalar components of the vector, in order
    :arg offset: the first component of the factor in the product cell
    :returns: the component that ``zeta`` selects

    Selecting with a :class:`gem.Delta` keeps the components apart, so that
    contracting two of these over ``zeta`` cancels the components that do not
    coincide.
    """
    return reduce(gem.Sum, (gem.Product(gem.Delta(zeta, i), v)
                            for i, v in enumerate(components, start=offset)))


def select_vector_transformer(element, mapping):
    """Return the component map from a tensor product to H(curl) or H(div).

    Select the factor carrying a 1-form for H(curl) or a (d-1)-form
    for H(div), where d is the dimension of the factor. Place its
    components after the coordinate axes of the preceding factors.
    Rotate planar vectors when the Piola mapping changes.
    """
    hdiv = mapping == "contravariant piola"

    offset = 0
    for factor in element.factors:
        dim = factor.cell.get_spatial_dimension()
        if factor.formdegree == (dim - 1 if hdiv else 1):
            break
        offset += dim
    else:
        raise ValueError(f"No factor carries the required form for {mapping}.")

    if not element.value_shape:
        # Use the globally consistent edge orientations of the reference
        # quadrilateral, rightward horizontally and upward vertically,
        # as the positive directions for tangential vectors. Rotate them
        # 90 degrees anticlockwise for the positive normal directions.
        sign = gem.Literal(-1 if hdiv and offset == 0 else 1)
        return lambda v, zeta: select_component(zeta, (sign * v,), offset)

    if element.mapping == mapping:
        # Pad the vector on the base cell, maintaining its direction.
        return lambda v, zeta: select_component(zeta, (v[i] for i in range(dim)), offset)

    if dim != 2 or element.mapping not in {"covariant piola", "contravariant piola"}:
        raise ValueError(f"Cannot convert {element.mapping} to {mapping} in dimension {dim}.")
    if hdiv:
        # Rotate the tangential vector on the base cell 90 degrees
        # clockwise and pad it into a 3-vector.
        return lambda v, zeta: select_component(zeta, (v[1], -v[0]), offset)
    # Rotate the normal vector on the base cell 90 degrees
    # anticlockwise and pad it into a 3-vector.
    return lambda v, zeta: select_component(zeta, (-v[1], v[0]), offset)
