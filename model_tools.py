
from typing import Callable, Iterable, Literal
from datetime import datetime

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, scale, minmax_scale,
    FunctionTransformer
)
from sklearn.impute import SimpleImputer, KNNImputer

from sklearn.neighbors import KernelDensity

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor

from sklearn.model_selection import (
    train_test_split, KFold, StratifiedKFold,
    GridSearchCV
)

# from sklearn.model_selection import TimeSeriesSplit
from sklearn.feature_selection import SequentialFeatureSelector

from sklearn.metrics import (
                            mean_absolute_percentage_error,
                            mean_absolute_error,
                            mean_squared_error
                            )
from sklearn.metrics import make_scorer, get_scorer
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve


def sMAPE(y_true: Iterable, y_pred: Iterable):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    hp = (y_true + y_pred)/2
    hp = np.where(hp==0, np.nan, hp)
    return np.nan_to_num(np.abs((y_pred - y_true)/hp)).sum()


def wrap_estimator(
        estimator,
        scaler,
        transforms: tuple[Callable] | list[tuple[Callable]] | None = None
):
    if isinstance(transforms, tuple) and (not isinstance(transforms[0], tuple)):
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


def importance_scan(
        X: pd.DataFrame,
        y: pd.Series,
        model: Pipeline,
        strat: np.ndarray | None = None,
        transformed_regressor: bool = False
) -> pd.DataFrame:
    """
    This runs a K-fold Splot on the dataset, trains the model on each fold,
    and a df with the (uniformly) non-zero importances for each training.
    """
    skf = KFold(n_splits=10) if strat is None else StratifiedKFold(n_splits=10)
    args = [X] if strat is None else [X, strat]
    importances = []
    print('Starting:', datetime.now().strftime('%H:%M:%S'))
    for i, (tr_idx, te_idx) in enumerate(skf.split(*args)):
        print(f'Split {i} Starting:', datetime.now().strftime('%H:%M:%S'))
        pipe = clone(model).fit(X.iloc[tr_idx], y.iloc[tr_idx])
        importances.append(get_importances(pipe, transformed=transformed_regressor))
    imp = pd.DataFrame(importances)
    print('Finished:', datetime.now().strftime('%H:%M:%S'))
    return imp.T[(imp > 0).apply(all)].T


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


def get_cdf(p_hat: np.ndarray, y: np.ndarray, scale: bool = False) -> tuple:
    p = []
    lows = []
    highs = []
    for t in (thresh := np.arange(.01,1,.01)):
        tp = np.mean(p_hat<=t)
        tlow = np.mean(y[p_hat<=t])
        thigh = np.mean(y[p_hat>=t])
        if scale:
            tlow /= np.mean(y)
        p.append(tp)
        lows.append(tlow)
        highs.append(thigh)
    return thresh, np.array(p), np.array(lows), np.array(highs)


def get_density(
        x: np.ndarray,
        bw: float | None = None,
        shrink: bool = False,
        return_threshold = False
) -> np.ndarray | tuple:
    _bw = .02 * (x.max() - x.min()) if bw is None else bw
    thresh = np.linspace(x.min(), x.max(), 100)
    kde = KernelDensity(bandwidth=_bw)
    kde.fit(x.reshape(-1,1))
    vol = kde.score_samples(thresh.reshape(-1,1))
    vol = np.exp(vol)
    vol = vol/np.max(vol) if shrink else vol
    if return_threshold:
        return thresh, vol
    return vol


def plot_cdf(
        p_hat:np.ndarray,
        y: np.ndarray,
        scale: bool = False,
        pr: bool = False
) -> None:
    if type(y) is pd.Series:
        y = y.values
    t, p, y_low, y_high = get_cdf(p_hat, y, scale=scale)
    vol = get_density(p_hat, shrink=True, return_threshold=True)
    plt.fill_between(*vol, color='red', alpha=0.3)
    plt.plot(t, p, color='red', label='prediction cdf')
    if pr:
        prec, recall, th = precision_recall_curve(y, p_hat)
        plt.plot(
            th, prec[:-1],
            color='blue',
            linestyle='--',
            alpha=0.5,
            label='Precision (TP/PP)'
        )
        fpr, tpr, th = roc_curve(y, p_hat)
        plt.plot(
            th, tpr,
            color='green',
            linestyle='--',
            alpha=0.5,
            label='Recall (TP/AP)'
        )
        plt.plot(
            th, fpr,
            color='red',
            linestyle='--',
            alpha=0.5,
            label='False Positive Rate'
        )
        diff = np.argmax(np.abs(tpr - fpr))
        plt.vlines(th[diff],fpr[diff],tpr[diff],color='gray',linestyles='--')
    else:
        low_label = 'pct trues below p' if not scale else "pct falses below p"
        high_label = "pct trues above p"
        plt.plot(t, y_low, color='blue', label=low_label)
        plt.plot(t, y_high, color='green', label=high_label)
    plt.xlabel('Threshold')
    plt.ylabel('Density or Value')
    plt.legend()


def jitter(x: np.ndarray) -> np.ndarray:
    return x + np.random.normal(0, x.mean()/10)


def plot_roc(y, p, color: str | None = None, label: str = '') -> None:
    fpr, tpr, th = roc_curve(y, p)
    auc = np.round(roc_auc_score(y, p), 2)
    plt.plot(fpr, tpr, color=color, label=f'{label}: {auc=}')
    args = []
    for t in np.linspace(0,1,5):
        arg = np.argmax(th<=t)
        plt.text(fpr[arg], 0, str(t), color=color)
        args.append(arg)
    plt.scatter(fpr[args], tpr[args], color=color)
    plt.title('ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')


class resampler:
    __min_subsample = 30

    @classmethod
    def set_subsample_min(cls, value) -> None:
        cls.__min_subsample = value
    
    @classmethod
    def __validate_size(
        cls,
        size: int | float,
        n_classes: int
    ) -> None:
        if size < 0:
            raise ValueError(f"{size=} cannot be less than zero")
        if (size != int(size)) and (size > 1):
            raise ValueError(f"Float {size=} must be a valid proportion")
        nmin = cls.__min_subsample * n_classes
        if (size == int(size)) and (size > 1) and (size < nmin):
            raise ValueError(f"Integer {size=} cannot be smaller than {nmin} "
                             f"(n_classes * min_subsample)")
    
    @classmethod
    def get_valid_counts(cls, y: pd.Series, size: int | float) -> tuple:
        classes, cts = np.unique(y, return_counts=True)
        cls.__validate_size(size,len(classes))
        if size > 1:
            size = size / len(y)
        cts = (size*cts).round().astype(int)
        if any(cts < cls.__min_subsample):
            bad_classes = classes[cts < cls.__min_subsample]
            raise ValueError(f"{bad_classes} contain too few elements: {list(cts)}.")
        return classes, cts
    
    @classmethod
    def undersample(
        cls,
        X: pd.DataFrame,
        y: pd.Series,
        proportion: float = 1.0,
        replace: bool = False
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Undersamples larger classes to equal the size of the smallest class
        """
        assert proportion <= 1.0, "proportion argument must be 1 or less"
        classes, cts = cls.get_valid_counts(y, proportion)
        i_ = np.argmin(cts)
        k_ = int(cts[i_])
        idx = []
        for cat in classes:
            pos_idx = X.index[y==cat]
            idx += list(np.random.choice(pos_idx, size=k_, replace=replace))
        return X.loc[idx], y.loc[idx]
    
    @classmethod
    def oversample(
        cls,
        X: pd.DataFrame,
        y: pd.Series,
        size: int | float = 1.0
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Oversamples smaller classes to equal the size of the largest class
        """
        classes, cts = cls.get_valid_counts(y, size)
        i_ = np.argmax(cts)
        k_ = int(cts[i_])
        idx = []
        for cat in classes:
            pos_idx = X.index[y==cat]
            idx += list(np.random.choice(pos_idx, size=k_, replace=True))
        return X.loc[idx], y.loc[idx]
    
    @classmethod
    def supersample(
        cls,
        X: pd.DataFrame,
        y: pd.Series,
        size: int | float = 1.0
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Alias for oversample method
        """
        return cls.oversample(X, y, size)
    

