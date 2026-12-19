import gem


def test_replace_reports_used_entries():
    x = gem.Variable("x", ())
    y = gem.Variable("y", ())
    z = gem.Variable("z", ())

    result, used = gem.replace_node(x + y, {x: z}, return_used=True)

    assert result == z + y
    assert used == {x}


def test_replace_leaves_numbers_terminals_and_indices_unchanged():
    i = gem.Index(extent=2)
    x = gem.Variable("x", ())

    assert gem.replace_node(3, {}) == 3
    assert gem.replace_node(x, {}) is x
    assert gem.replace_node(i, {}) is i


def test_replace_literal_inside_expression():
    value = gem.Literal(3)
    replacement = gem.Literal(7)
    x = gem.Variable("x", ())

    assert gem.replace_node(value + x, {value: replacement}) == replacement + x


def test_replace_index_in_indexed_expression():
    i = gem.Index(extent=3)
    j = gem.Index(extent=3)
    x = gem.Variable("x", (3,))

    assert gem.replace_node(x[i], {i: j}) == x[j]


def test_replace_reconstructs_variable_index():
    x = gem.Variable("x", (), dtype=gem.uint_type)
    y = gem.Variable("y", (), dtype=gem.uint_type)

    assert gem.replace_node(gem.VariableIndex(x), {x: y}) == gem.VariableIndex(y)


def test_replace_reconstructs_generic_node():
    x = gem.Variable("x", ())
    y = gem.Variable("y", ())
    z = gem.Variable("z", ())

    assert gem.replace_node(x + y, {x: z}) == z + y


def test_replace_reconstructs_list_tensor():
    x = gem.Variable("x", ())
    y = gem.Variable("y", ())
    z = gem.Variable("z", ())

    assert gem.replace_node(gem.ListTensor([x, y]), {x: z}) == gem.ListTensor([z, y])


def test_replace_reconstructs_component_tensor():
    i = gem.Index(extent=2)
    x = gem.Variable("x", ())
    y = gem.Variable("y", ())
    expression = gem.ComponentTensor(x * gem.Delta(i, 0), (i,))
    expected = gem.ComponentTensor(y * gem.Delta(i, 0), (i,))

    assert gem.replace_node(expression, {x: y}) == expected


def test_replace_component_tensor_with_variable():
    i = gem.Index(extent=2)
    j = gem.Index(extent=2)
    x = gem.Variable("x", ())
    tensor = gem.ComponentTensor(x * gem.Delta(i, 0), (i,))
    replacement = gem.Variable("replacement", (2,))

    expr = tensor[j] + 2
    expected = replacement[j] + 2

    assert gem.replace_node(expr, {tensor: replacement}) == expected


def test_replace_reconstructs_indexed():
    i = gem.Index(extent=2)
    x = gem.Variable("x", (2,))
    y = gem.Variable("y", (2,))

    assert gem.replace_node(x[i], {x: y}) == y[i]


def test_replace_reconstructs_flexibly_indexed():
    i = gem.Index(extent=2)
    x = gem.Variable("x", (2,))
    y = gem.Variable("y", (2,))
    expression = gem.FlexiblyIndexed(x, ((0, ((i, 1),)),))

    assert gem.replace_node(expression, {x: y}) == gem.FlexiblyIndexed(y, ((0, ((i, 1),)),))


def test_replace_reconstructs_index_sum():
    i = gem.Index(extent=2)
    x = gem.Variable("x", ())
    y = gem.Variable("y", ())
    expression = gem.IndexSum(x * gem.Delta(i, 0), (i,))
    expected = gem.IndexSum(y * gem.Delta(i, 0), (i,))

    assert gem.replace_node(expression, {x: y}) == expected
