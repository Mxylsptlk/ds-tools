
from typing import Callable, Iterable, Literal
from functools import partial
from itertools import chain

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler, OneHotEncoder, TargetEncoder,
    MinMaxScaler, scale, minmax_scale,
    FunctionTransformer, PolynomialFeatures
)
from sklearn.impute import SimpleImputer, KNNImputer

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor

from sklearn.model_selection import train_test_split, GridSearchCV

# from sklearn.model_selection import TimeSeriesSplit
from sklearn.feature_selection import SequentialFeatureSelector

from sklearn.metrics import (
                            mean_absolute_percentage_error,
                            mean_absolute_error,
                            mean_squared_error
                            )
from sklearn.metrics import make_scorer, get_scorer


def sMAPE(y_true: Iterable, y_pred: Iterable):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    hp = (y_true + y_pred)/2
    return np.abs((y_pred - y_true)/hp).sum()


def wrap_estimator(
        estimator,
        scaler,
        transforms: tuple[Callable] | list[tuple[Callable]] | None = None
):
    if isinstance(transforms, Iterable) and (not isinstance(transforms[0], Iterable)):
        transforms = [transforms]
    transforms = [] if transforms is None else transforms
    est_transform_list = []
    for i, transform in enumerate(transforms):
        est_transform_list.append(
            (f'xform{i}', FunctionTransformer(*transform))
        )
    y_pipe = Pipeline([
        *est_transform_list,
        ('scaler', scaler)
        ])
    estimator = TransformedTargetRegressor(
        estimator,
        transformer=y_pipe
    )
    return estimator

def get_estimator_and_scaler(
        model: str,
        y_transforms: list[tuple]|None = None,
        param_grid: dict | list[dict] | None = None,
        **estimator_kwargs
) -> tuple:
    """
    Returns tuple of estimator and appropriate scaler
        for chosen model
    """
    match model:
        case 'rf':
            estimator = RandomForestRegressor(**estimator_kwargs)
            scaler = MinMaxScaler()
        case 'gb':
            estimator = GradientBoostingRegressor(**estimator_kwargs)
            scaler = MinMaxScaler()
        case 'linear':
            estimator = LinearRegression(**estimator_kwargs)
            scaler = StandardScaler()
    if param_grid is not None:
        estimator = GridSearchCV(estimator, param_grid)
    estimator = wrap_estimator(estimator, scaler, y_transforms)
    return estimator, scaler


def get_transformer_list(
        features: dict,
        scaler,
        pipes: dict[str, Pipeline] | Callable
) -> list[tuple]:
    if callable(pipes):
        pipes = pipes(scaler)
    transformer_list = []
    errors = [f for f in features.keys() if f not in pipes.keys()]
    if len(errors):
        raise KeyError(f"pipes not included for {errors}")
    for k, feats in features.items():
        transformer_list.append((k, pipes.get(k), feats))
    return transformer_list


def get_pipelist(
        estimator,
        scaler,
        features: dict,
        pipes: dict | Callable = dict(),
        select_features: Literal['forward', 'backward'] | None = None,
        imputer: Literal['knn', 'simple'] = 'knn'
) -> list[tuple]:
    """
    Get full pipelist for sklearn pipeline
    Usage:
        get_pipelist(
            *get_estimator_and_scaler(model [, y_transforms, param_grid]),
            features (dictionary in form of [pipename, featureslist])
        )
    """
    transformer_list = get_transformer_list(features, scaler, pipes)
    pipelist = [
        ('transformer', ColumnTransformer(transformers = transformer_list))
    ]
    match imputer:
        case 'knn':
            pipelist += [('imputer', KNNImputer(n_neighbors=10))]
        case 'simple':
            pipelist += [('imputer', SimpleImputer())]
    
    if not not select_features:
        pipelist += [('Selector', SequentialFeatureSelector(estimator, direction=select_features))]

    pipelist += [('estimator', estimator)]
    return pipelist


def get_importances(pipe, transformed = True) -> pd.Series:
    """
    This grabs importance from a full pipeline with labeled features.
    Only useful/functional if pipe[:-1] has get_feature_names_out()
    """
    regressor = pipe[-1]
    if transformed:
        regressor = regressor.regressor_
    importances = regressor.feature_importances_
    names = [c.split('__')[-1] for c in pipe[:-1].get_feature_names_out()]
    idx = np.argsort(importances)
    
    return pd.Series(importances[idx], index = np.array(names)[idx])

def plot_importances(
        pipe,
        transformed = True,
        title: str = 'Feature Importance'
) -> None:
    """
    Plot feature importances directly from pipe.
    Here because this is annoying to do repeatedly.
    """
    importances = get_importances(pipe, transformed)
    
    plt.barh(
        importances.index.tolist(),
        importances.tolist()
    )
    plt.title(title)
    plt.show()


def extract_features(pipe: Pipeline) -> list[str]:
    return [
        c.split('__')[-1]
        for c in pipe[:-1].get_feature_names_out()
    ]

def update_features_list(
        features: dict[str, list[str]],
        chosen_features: list[str]
) -> dict[str, list[str]]:
    new_features = dict()
    for k, value in features.items():
        feats = set(value).intersection(chosen_features)
        if len(feats) > 0:
            new_features[k] = list(feats)
    return new_features

