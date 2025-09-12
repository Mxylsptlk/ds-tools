from typing import Iterable
from functools import partial
import numpy as np
import pandas as pd
from Levenshtein import distance


def term_distance(x: str, w: str) -> int:
    """
    Similar to Levenshtein but with entire terms instead of letters
    """
    xx = [t.lower() for t in x.split(' ')]
    ww = [t.lower() for t in w.split(' ')]
    return max(len(xx), len(ww)) - len(set(xx).intersection(ww))


def term_match(x: str, w: str) -> float:
    """
    Proportion of longest string that has intersecting terms with shortest
    """
    xx = [t.lower() for t in x.split(' ')]
    ww = [t.lower() for t in w.split(' ')]
    return len(set(xx)&set(ww)) / max(len(xx), len(ww))


def prop_match(x: str, w: str) -> float:
    """
    Inverse Levenshtein proportion
    """
    return 1 - distance(x,w) / max(len(x), len(w))


def min_dist(x: str, w: str) -> int:
    """
    Minimum of Levenshtein and Term Distance
        ('Moses' and 'Abraham' should be equally distant to 'Abraham Moses')
    """
    return min(distance(x, w), term_distance(x, w))


def closest_str_idx(x: str, v: Iterable) -> int:
    """
    Find index of closest string to [x] in an array [v] of strings
    """
    dist = [min_dist(x, w) for w in v]
    return int(np.argmin(dist))


def closest_str(x: str, v: Iterable[str]) -> str:
    """
    Find closest string to [x] in an array [v] of strings
    """
    return list(v)[closest_str_idx(x, v)]


def smallest_str_distance(x: str, v: Iterable[str]) -> float:
    """
    Find closest distance in array of strings [v] to string [x]
    """
    dist = [min_dist(x, w) for w in v]
    return np.min(dist)


