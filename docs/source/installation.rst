.. title:: Installation


============
Installation
============

FIAT is normally installed as part of an installation of FEniCS.
If you are using FIAT as part of the FEniCS software suite, it
is recommended that you follow the
`installation instructions for FEniCS
<https://fenics.readthedocs.io/en/latest/>`__.

To install FIAT itself, read on below for a list of requirements
and installation instructions.


Requirements and dependencies
=============================

FIAT requires Python 3.11 or later. Pip installs the required packages
listed in ``pyproject.toml``. Install the test dependencies with
``pip install '.[test]'`` to run the test suite. These include SymPy for
symbolic reference calculations and compatibility tests.

Installation instructions
=========================

To install FIAT, download the source code from the
`FIAT Bitbucket repository
<https://bitbucket.org/fenics-project/fiat>`__,
and run the following command:

.. code-block:: console

    pip install .

To install to a specific location, add the ``--prefix`` flag
to the installation command:

.. code-block:: console

    pip install --prefix=<some directory> .
