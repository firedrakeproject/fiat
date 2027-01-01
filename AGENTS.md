# FIAT

This repository holds FIAT, FInAT and GEM. FIAT implements finite elements from the literature:
each element follows the paper that defines its polynomial space and its degrees of freedom. FIAT
tabulates the basis functions on reference cells, FInAT maps them to physical cells as GEM
expressions, and TSFC compiles GEM.
Reviewers read every line of a pull request, so each change should be easy to follow and easy to
justify. Firedrake numbers the closure of each cell in the FIAT entity order, so a change to the
entity numbering of a reference cell changes Firedrake meshes.

## Core Working Rules

* Reuse or extend `CiarletElement`, `PolynomialSet`, the expansion sets, `DualSet`, `Functional`
  and the quadrature schemes.
* Fix bugs at their root cause, in the component where the cause is (FIAT, FInAT, GEM, UFL or
  Firedrake). Fix an inconsistency of an element in the element, not in the code that uses it.
* Express degrees of freedom through `Functional` subclasses. Reuse an existing subclass, or add a
  new one to `FIAT/functional.py` when none fits, instead of assembling raw weights inline in a dual set.
* Do not dig into functional internals such as `pt_dict` in element definitions. Get points from the
  reference cell or the quadrature rule that defines the degree of freedom.
* Avoid branching on the cell, degree, element family or dimension.
* Check in one place the cells and degrees for which the paper defines the element, and raise an
  exception for the other cases.
* Start a new element from the nearest existing element with the same cell, mapping, continuity
  and tensor-product structure.
* Before committing, compare the diff against the closest existing implementation. Match its
  structure, notation, naming and level of abstraction. Simplify until the code looks native to
  the repository.
* Debug a failure by comparison with the nearest existing element that works.
* Fix the bugs that you find when the fix is obvious. Flag the others for the human contributor.
* Read the signature of an API in the installed source before you call it.
* Describe the current code in comments and docstrings, not earlier versions of it.

## New Abstractions

Apply each rule below to each new abstraction before the pull request is ready.

* Write each new abstraction in the notation of the papers that define the elements, so that a
  reader can check the code against those papers.
* Write a formula from a paper as a formula, not as a table of its values.
* Put each new abstraction in the module that owns the mathematical object that it builds, not in
  the module of its first caller.
* Make the interface of each new abstraction state only the mathematical object. Keep the basis,
  the normalization and the ordering in the implementation.
* Give each function one job, and use the existing helper for each job.
* Use each new abstraction in at least two places. Rewrite the existing code that does the same
  mathematics by hand. If only one caller can use the new code, put the code in that caller.
* Make each new abstraction accept every cell dimension, simplicial complex from `FIAT.macro` and
  degree, or raise an exception.
* Compute each derived value, such as a degree or a dimension, from the object that defines it,
  not again in another module.

## Coding Style

* Raise `ValueError` for invalid input and `NotImplementedError` for a valid case that is not
  implemented, with a message that tells the user what went wrong.
* Initialize attributes in `__init__`, or use `functools.cached_property`. Do not use `hasattr` or
  `getattr(obj, "x", None)` to find attributes.
* Operate on arrays of points with NumPy, not with Python loops.
* Add type hints and numpydoc docstrings to new functions outside tests. Use Sphinx-resolvable
  types, for example `collections.abc.Iterable | None`.
* In the docstring of each element class, cite the paper that defines the element, and the table
  or equation in that paper.
* Write comments in ASD-STE100 and in the imperative mood: "Return the dual set".

## Testing

* Compare against an exact or independently computed value, so that the test fails without the
  fix. Do not hardcode numbers copied from a previous run.
* Test through `tabulate`, `dual_basis`, `entity_dofs` and the quadrature rules, not through
  internal helpers.
* Check one property in each test, and name the test after it. Use one `parametrize` decorator for
  each parameter.
* Add tests to the existing file for the module, for example `test/FIAT/unit/test_<module>.py`.

## Pull Requests

1. Read the full diff and check it against this file.
2. Run `make lint` and the test file for the changed module. When the change alters a tabulation or
   an entity numbering, also run the Firedrake tests that use it, after `firedrake-clean`.
3. Before you report a test failure, record the branch and commit of FIAT, UFL and Firedrake.
4. Target `release` for bug fixes and documentation, and `main` for new features.
5. Declare the AI tool that you used, and add the `LLM used` label. A human contributor leads the
   pull request, understands every change and answers the reviewers. Do not use AI tools for issues
   labelled `good first issue`.

## Anti-Patterns

### A Table Of Cases Instead Of The Formula

```python
# WRONG
ENRICHMENT = {(2, 3): [(2, 1, 1)], (2, 4): [(2, 1, 1), (2, 2, 1)]}
# RIGHT
space = P(degree) + bubbles * P(degree - 2)
```

### Mathematics Written By Hand In The Element Module

```python
# WRONG: wuxu.py projects b_T P_1 onto P_k with its own quadrature rule
bubble_coeffs[:dimp1, :] = numpy.dot(bT_at_qpts * p1_at_qpts * Qwts, pk_at_qpts.T)
# RIGHT: bernstein.py owns the construction
monomials = polynomials(sd, 3) + bubble(sd, sd) * polynomials(sd, 1)
```

### A Derived Value Written Again

```python
# WRONG: finat/ufl/elementlist.py
if tdim == 2 and order < 5:
    embedded_degree = order + 1
# RIGHT
embedded_degree = KongMulderVeldhuizenMonomials(tdim, order).degree
```
