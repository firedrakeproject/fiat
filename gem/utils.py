import collections
import functools
import numbers
from functools import cached_property  # noqa: F401
from typing import Any

import numpy as np


def groupby(iterable, key=None):
    """Groups objects by their keys.

    :arg iterable: an iterable
    :arg key: key function

    :returns: list of (group key, list of group members) pairs
    """
    if key is None:
        key = lambda x: x
    groups = collections.OrderedDict()
    for elem in iterable:
        groups.setdefault(key(elem), []).append(elem)
    return groups.items()


@functools.singledispatch
def safe_repr(obj: Any) -> str:
    """Return a 'safe' repr for an object, accounting for floating point error.

    Parameters
    ----------
    obj :
        The object to produce a repr for.

    Returns
    -------
    str :
        A repr for the object.

    """
    raise TypeError(f"Cannot provide a safe repr for {type(obj).__name__}")


@safe_repr.register(str)
def _(text: str) -> str:
    return text


@safe_repr.register(numbers.Integral)
def _(num: numbers.Integral) -> str:
    return repr(num)


@safe_repr.register(numbers.Real)
def _(num: numbers.Real) -> str:
    # set roundoff to close-to-but-not-exactly machine epsilon
    precision = np.finfo(num).precision - 2
    return "{:.{prec}}".format(num, prec=precision)


@safe_repr.register(np.ndarray)
def _(array: np.ndarray) -> str:
    return f"{type(array).__name__}([{', '.join(map(safe_repr, array))}])"


@safe_repr.register(list)
def _(list_: list) -> str:
    return f"[{', '.join(map(safe_repr, list_))}]"


@safe_repr.register(tuple)
def _(tuple_: tuple) -> str:
    return f"({', '.join(map(safe_repr, tuple_))})"
