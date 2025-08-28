from typing import Iterable
from functools import partial
import numpy as np
import pandas as pd


def projectab(a: Iterable, b: Iterable) -> np.ndarray:
    """
    Projection of a vector onto b vector
    """
    a = np.array(a)
    b = np.array(b)
    return np.dot(a,b) / np.dot(b,b) * b


def orthoprojab(a: Iterable, b: Iterable) -> np.ndarray:
    """
    Orthogonal projection of a vector from b vector
    """
    return np.array(a) - projectab(a, b)


def orthonorm(a: Iterable, b: Iterable) -> np.ndarray:
    a_on_b = projectab(a, b)
    o = orthoprojab(a, b)
    return np.dot(o,o) * np.sign(np.sum(o))


def maxima(v: Iterable) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns numerical indices of local maxima along with their sign
        (positive for maxima, negative for minima)
    """
    v = np.array(v)
    vdiff = np.diff(v)
    sign_diff = np.diff(np.sign(vdiff))
    maxima, = np.where(sign_diff)
    return maxima, -np.sign(sign_diff[maxima])


def inflections(v: Iterable) -> list[tuple]:
    """
    Returns numerical indices of inflection points along with their sign
        (positive for acceleration, negative for deceleration)
    """
    v = np.array(v)
    vdiff = np.diff(v, 2)
    inflections_a, = np.where((vdiff == 0) & (np.diff(v)[1:] != 0))
    sign_diff = np.diff(np.sign(vdiff))
    inflections_b, = np.where(np.abs(sign_diff) == 2)
    inflections = np.append(inflections_a, inflections_b)
    return list(zip(inflections + 1, np.sign(sign_diff[inflections])))


def elbows(v: Iterable) -> list[tuple]:
    """
    This is a sketchy elbows function to account for changes in inflection
        (i.e. concavity)
    Returns list of tuples of (elbow, direction) with
        elbow: numerical index of elbow location
        direction: -1 if curve right of (xmax, ymax) vector, +1 if to the left
    """
    xy = np.array(list(enumerate(v)))
    get_norm = partial(orthonorm, b=xy[-1])
    _norms = np.array(list(map(get_norm, xy)))
    i_0 = 0
    elbows = []
    d = -1
    _norm_diffs = np.diff(np.sign(_norms))[1:-1]
    cross_points, = np.where(_norm_diffs)
    for i_1 in cross_points:
        d = np.sign(_norm_diffs[i_1])
        idx = np.argmax(np.abs(_norms)[i_0:i_1+1]) + i_0 - np.sign(i_0)
        elbows.append((int(xy[idx][0]), int(d)))
        i_0 = i_1 + 1
    idx = np.argmax(_norms[i_0:]) + i_0 - np.sign(i_0)
    elbows.append((int(xy[idx][0]), -d))
    return elbows

