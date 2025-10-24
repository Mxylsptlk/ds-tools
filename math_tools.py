from typing import Iterable, Sequence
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
    _maxima, = np.where(sign_diff)
    return _maxima, -np.sign(sign_diff[_maxima])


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


def elbows(v: Sequence) -> tuple[int, int]:
    """
    This is a sketchy elbows function to account for changes in concavity
    Returns min and max elbows (elbow under and elbow over), respectively.
    If the graph doesn't change concavity over the crossline,
        it will return the same number twice.
    """
    v = list(v)
    if v[-1] < v[0]:
        v = [np.max(v) - vv for vv in v]
    xy = np.array(list(enumerate(v)))
    get_norm = partial(orthonorm, b=xy[-1])
    _norms = np.array(list(map(get_norm, xy)))
    i_0 = 0
    elbows = []
    d = -1
    _norm_diffs = np.diff(np.sign(_norms))[1:-1]
    cross_points, = np.where(_norm_diffs)
    for i_1 in cross_points:
        tNorms = _norms[i_0:i_1+1]
        idx = np.argmax(np.abs(tNorms)) + i_0 - np.sign(i_0)
        elbows.append((int(xy[idx][0]), _norms[idx]))
        i_0 = i_1 + 1
    tNorms = _norms[i_0:]
    idx = np.argmax(np.abs(tNorms)) + i_0 - np.sign(i_0)
    elbows.append((int(xy[idx][0]), _norms[idx]))
    elbows = np.array(elbows).T
    return elbows[0][np.argmin(elbows[1])], elbows[0][np.argmax(elbows[1])]


def vert_elbow(x: Iterable, y: Iterable|None = None) -> int:
    """
    Simpler but less accurate elbow function.
    Just returns the single maximum vertical distance
        from the linear interpolation line.
    """
    if y is None:
        y = np.array(x)
        x = np.array(range(len(y)))
    else:
        y = np.array(y)
        x = np.array(x)
    xy = np.array([[x[0],x[-1]], [y[0], y[-1]]])
    y2 = np.interp(x, *xy)
    return x[np.argmax(np.abs(y2-y))]
    
    