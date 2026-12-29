# Copyright (C) 2008 Robert C. Kirby (Texas Tech University)
#
# This file is part of FIAT (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Several functions related to the one-dimensional jacobi polynomials:
Evaluation, evaluation of derivatives, plus computation of the roots
via Newton's method.  These mainly are used in defining the expansion
functions over the simplices and in defining quadrature
rules over each domain."""

import numpy


def eval_jacobi(a, b, n, x):
    """Evaluates the nth jacobi polynomial with weight parameters a,b at a
    point x. Recurrence relations implemented from the pseudocode
    given in Karniadakis and Sherwin, Appendix B"""

    if 0 == n:
        # Get zeros of the right shape
        return 0.0 * x + 1.0
    elif 1 == n:
        return 0.5 * (a - b + (a + b + 2.0) * x)
    else:  # 2 <= n
        apb = a + b
        pn2 = 1.0
        pn1 = 0.5 * (a - b + (apb + 2.0) * x)
        p = 0
        for k in range(2, n + 1):
            a1 = 2.0 * k * (k + apb) * (2.0 * k + apb - 2.0)
            a2 = (2.0 * k + apb - 1.0) * (a * a - b * b)
            a3 = (2.0 * k + apb - 2.0)  \
                * (2.0 * k + apb - 1.0) \
                * (2.0 * k + apb)
            a4 = 2.0 * (k + a - 1.0) * (k + b - 1.0) \
                * (2.0 * k + apb)
            a2 = a2 / a1
            a3 = a3 / a1
            a4 = a4 / a1
            p = (a2 + a3 * x) * pn1 - a4 * pn2
            pn2 = pn1
            pn1 = p
        return p


def eval_jacobi_batch(a, b, n, xs):
    """Evaluates all jacobi polynomials with weights a,b
    up to degree n.  xs is a numpy.array of points.
    Returns a two-dimensional array of tabulations, where the
    rows correspond to the Jacobi polynomials and the
    columns correspond to the points."""
    result = numpy.zeros((n + 1, *xs.shape[:-1]), xs.dtype)
    result[0] = 1.0

    if n > 0:
        xsnew = xs.reshape(result.shape[1:])
        result[1] = 0.5 * (a - b + (a + b + 2.0) * xsnew)

        apb = a + b
        for k in range(2, n + 1):
            a1 = 2.0 * k * (k + apb) * (2.0 * k + apb - 2.0)
            a2 = (2.0 * k + apb - 1.0) * (a * a - b * b)
            a3 = (2.0 * k + apb - 2.0)  \
                * (2.0 * k + apb - 1.0) \
                * (2.0 * k + apb)
            a4 = 2.0 * (k + a - 1.0) * (k + b - 1.0) \
                * (2.0 * k + apb)
            a2 = a2 / a1
            a3 = a3 / a1
            a4 = a4 / a1
            result[k] = (a2 + a3 * xsnew) * result[k-1] \
                - a4 * result[k-2]
    return result


def eval_jacobi_deriv(a, b, n, x):
    """Evaluates the first derivative of P_{n}^{a,b} at a point x."""
    if n == 0:
        return 0.0
    else:
        return 0.5 * (a + b + n + 1) * eval_jacobi(a + 1, b + 1, n - 1, x)


def eval_jacobi_deriv_batch(a, b, n, xs, order=1):
    """Evaluates the derivative of the given order of all jacobi polynomials with
    weights a,b up to degree n.  xs is a numpy.array of points.
    Returns a two-dimensional array of points, where the
    rows correspond to the Jacobi polynomials and the
    columns correspond to the points."""
    results = numpy.zeros((n + 1, len(xs)), xs.dtype)
    if n+1 <= order:
        return results
    else:
        results[order:, :] = eval_jacobi_batch(a + order, b + order, n - order, xs)
    for j in range(order, n + 1):
        z = 1
        f = a + b + j + 1
        for l in range(order):
            z *= 0.5 * (f + l)
        results[j, :] *= z
    return results


def alpha_raising_matrix(alpha: int, size: int) -> numpy.ndarray:
    """Return the Jacobi alpha-raising matrix on [0, 1].

    For a polynomial with coefficients c in the orthonormal Jacobi basis
    with parameters (alpha, 0), R @ c gives its coefficients in the
    orthonormal basis with parameters (alpha + 1, 0).

    Parameters
    ----------
    alpha : int
        Exponent of the weight (1-y)**alpha.
    size : int
        Number of orthonormal Jacobi modes.

    Returns
    -------
    numpy.ndarray
        Upper bidiagonal matrix R of shape (size, size).
    """
    q = numpy.arange(size)
    h = 2*q + alpha + 1
    diagonal = (q+alpha+1) / numpy.sqrt(h*(h+1))
    superdiagonal = -q[1:] / numpy.sqrt(h[1:]*(h[1:]-1))
    return numpy.diag(diagonal) + numpy.diag(superdiagonal, 1)


def alpha_lowering_matrix(alpha, size):
    """Return the Jacobi alpha-lowering matrix on [0, 1].

    For a polynomial with coefficients c in the orthonormal Jacobi basis
    with parameters (alpha + 1, 0), L @ c gives its coefficients in the
    orthonormal basis with parameters (alpha, 0). This is the inverse of
    alpha_raising_matrix(alpha, size).

    Parameters
    ----------
    alpha : int
        Exponent of the weight (1-y)**alpha of the output.
    size : int
        Number of orthonormal Jacobi modes.

    Returns
    -------
    numpy.ndarray
        Upper triangular matrix L of shape (size, size).
    """
    q = numpy.arange(size)
    h = 2*q + alpha + 1
    # Evaluate the Jacobi polynomials at y=1.
    at_one = numpy.cumprod(numpy.append(1.0, (q[1:] + alpha) / q[1:]))
    return numpy.triu(numpy.outer(numpy.sqrt(h) * at_one, numpy.sqrt(h+1) / ((q+alpha+1) * at_one)))


def alpha_lowering_isometry(alpha, size):
    """Return the matrix of f -> (1-y) f from Jacobi weight alpha+2 to alpha on [0, 1].

    For a polynomial f with coefficients c in the orthonormal Jacobi basis
    with parameters (alpha + 2, 0), S @ c gives the coefficients of (1-y) f
    in the orthonormal basis with parameters (alpha, 0). Both have the same
    norm,

        int (1-y)**alpha ((1-y) f)**2 dy = int (1-y)**(alpha+2) f**2 dy,

    so S has orthonormal columns, and products of these matrices do not
    amplify rounding errors.

    Parameters
    ----------
    alpha : int
        Exponent of the weight (1-y)**alpha of the output.
    size : int
        Number of orthonormal Jacobi modes of the input.

    Returns
    -------
    numpy.ndarray
        Matrix S of shape (size + 1, size).
    """
    # The adjoint of raising alpha lowers it and multiplies by (1-y).
    return alpha_raising_matrix(alpha, size+1).T @ alpha_lowering_matrix(alpha+1, size+1)[:, :-1]


def derivative_matrix(alpha, size):
    """Return the Jacobi derivative matrix on [0, 1].

    For a polynomial with coefficients c in the orthonormal Jacobi basis
    R_q with parameters (alpha, 0), D @ c gives the coefficients of its
    derivative in the same basis. Integration by parts of
    (1-y)**alpha R_i dR_j/dy for i < j gives

        D[i, j] = alpha int (1-y)**(alpha-1) R_i R_j dy - R_i(0) R_j(0).

    Parameters
    ----------
    alpha : int
        Exponent of the weight (1-y)**alpha.
    size : int
        Number of orthonormal Jacobi modes.

    Returns
    -------
    numpy.ndarray
        Strictly upper triangular matrix D of shape (size, size).
    """
    q = numpy.arange(size)
    scale = numpy.sqrt(2*q + alpha + 1)
    # Evaluate R_q / scale at the endpoints.
    at_zero = (-1.0)**q
    at_one = numpy.cumprod(numpy.append(1.0, (q[1:] + alpha) / q[1:]))
    D = numpy.outer(at_one, 1/at_one) - numpy.outer(at_zero, at_zero)
    return numpy.triu(numpy.outer(scale, scale) * D, 1)
