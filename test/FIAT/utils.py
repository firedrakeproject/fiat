import numpy


def span_greater_equal(A, B):
    """Check that the span of the rows of A contains the rows of B."""
    A = A.reshape(A.shape[0], -1).T
    B = B.reshape(B.shape[0], -1).T
    x, *_ = numpy.linalg.lstsq(A, B)
    return numpy.allclose(A @ x, B)


def span_equal(A, B):
    """Check that the rows of A and B span the same space."""
    return span_greater_equal(A, B) and span_greater_equal(B, A)
