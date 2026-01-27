from typing import Callable, Iterable, Literal, Sequence
import inspect
from functools import partial
from itertools import chain

import numpy as np
import pandas as pd
from scipy.special import logit, expit
from matplotlib import pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler, OneHotEncoder, TargetEncoder,
    MinMaxScaler, scale, minmax_scale,
    FunctionTransformer, PolynomialFeatures
)
from sklearn.impute import SimpleImputer, KNNImputer

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV

from sklearn.base import clone, BaseEstimator, TransformerMixin, RegressorMixin
from sklearn.exceptions import NotFittedError


class TwoPassImputer(BaseEstimator, TransformerMixin):
    """
    Class for column replacement and regression imputation.

    """
    def __init__(
            self,
            impute_these: str | list[str] | None = None,
            coalesce_by: str | list[str] | dict[str, str|list[str]] | None = None,
            relate_to: str | list[str] | dict[str, str|list[str]] | None = None,
            reg: bool | None = None,
            log: bool = False
    ) -> None:
        super().__init__()
        isstr = lambda obj: isinstance(obj, str)
        self.__impute_these = [impute_these] if isstr(impute_these) else impute_these
        self.__coalesce_col = coalesce_by
        self.__relate_to_cols = relate_to
        self.__reg = reg
        if (reg is None) and (relate_to is not None):
            self.__reg = True
        if self.__reg:
            self.__relate_to_cols = [relate_to] if isstr(relate_to) else relate_to
        self.__pivot = not reg
        self.__log = log
        self.__lr = dict()
        self.__pivots = dict()
        ##  ----    This is for sklearn.
        self.impute_these = impute_these
        self.coalesce_by = coalesce_by
        self.relate_to = relate_to
        self.reg = reg
        self.pivot = not reg
        self.log = log
    
    def coalesce(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if self.__coalesce_col is None:
            return X
        if isinstance(self.__coalesce_col, dict):
            for col, fillers in self.__coalesce_col.items():
                if isinstance(fillers, str):
                    fillers = [fillers]
                for filler in fillers:
                    if col in self.__impute_these:
                        X[col] = X[col].fillna(X[filler])
            return X
        coalesce = self.__coalesce_col
        if isinstance(coalesce, str):
            coalesce = [coalesce]
        for col in self.__impute_these:
            for c in coalesce:
                X[col] = X[col].fillna(X[c])
        return X
    
    @staticmethod
    def wrap_mator(mator, loggify: bool = False):
        pipelist = [('scale', StandardScaler())]
        if loggify:
            pipelist += [('log', FunctionTransformer(np.log1p, np.expm1))]
            pipelist = pipelist[::-1]
        transformer = Pipeline(pipelist)
        return TransformedTargetRegressor(mator, transformer=transformer)
    
    @property
    def __pipe(self) -> Pipeline:
        mator = self.wrap_mator(LinearRegression(), self.__log)
        return Pipeline([
            ('scale', StandardScaler()),
            ('regressor', mator)
        ])
    
    def __fit_regression(self, X, y):
        return clone(self.__pipe).fit(X[~y.isna()], y[~y.isna()])
    
    def get_feature_names_out(self, *args, **kwargs) -> list:
        if not hasattr(self, 'feature_names'):
            raise AttributeError(f"{self.__class__} not fit")
        else:
            return self.feature_names
    
    def fit(self, X: pd.DataFrame, y=None):
        if not (self.__reg or self.__pivot):
            return self
        X = X.copy()
        self.feature_names = X.columns.to_list()
        if self.__impute_these is None:
            self.__impute_these = X.columns.to_list()
        if self.__relate_to_cols is None:
            self.__relate_to_cols = {imp: [
                c for c in X.columns
                if c != imp
            ] for imp in self.__impute_these}
        relate_to = self.__relate_to_cols
        if isinstance(relate_to, dict):
            imputes = []
            for response, predictors in relate_to.items():
                if response not in self.__impute_these:
                    imputes.append(response)
                    continue
                if self.__reg:
                    self.__lr[response] = self.__fit_regression(
                        X[predictors],
                        X[response]
                    )
                else:
                    assert isinstance(response, str), f"relate_to must be string for pivoting."
                    self.__pivots[response] = (
                        X.groupby(predictors)[response]
                        .mean()
                    )
            # relate_to = list(chain(*relate_to.values()))
        # for response in imputes:
            if self.__reg:
                self.__lr[response] = self.__fit_regression(
                    X[predictors],
                    X[response]
                )
            else:
                assert isinstance(response, str), f"relate_to must be string for pivoting."
                self.__pivots[response] = (
                    X.groupby(predictors)[response]
                    .mean()
                )
        return self
    
    def transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        X = self.coalesce(X)
        if self.__reg:
            for response, model in self.__lr.items():
                predictors = self.__relate_to_cols
                if predictors is None:
                    raise ValueError(f"Imputer not properly fit. relate_to is None.")
                if isinstance(predictors, dict):
                    predictors = predictors[response]
                Y = pd.Series(model.predict(X[predictors]), index=X.index)
                X[response] = (
                    X[response]
                    .fillna(Y)
                )
            return X
        for response, pivot in self.__pivots.items():
            relate_to = self.__relate_to_cols
            if isinstance(relate_to, dict):
                relate_to = relate_to[response]
            X[response] = (
                X[response]
                .fillna(pivot.get(X[relate_to]))
            )
        return X


class MinMaxInflatedRegressor(BaseEstimator, RegressorMixin):
    def __init__(
            self,
            min: float | None = 0,
            max: float | None = None,
            classifier = LogisticRegression(),
            regressor = LinearRegression(),
            # link: tuple[Callable] | None = None
    ) -> None:
        super().__init__()
        nomin = min is None
        nomax = max is None
        # nolink = link is None
        if nomin and nomax:
            raise ValueError(f"Min or Max required for inflated model")
        # if nolink and (not nomin) and (not nomax):
        #     self.__link = (logit, expit)
        self.__min = min
        self.__max = max
        self.__classifier = classifier
        self.__regressor = regressor
        self.__estimators = dict()
        self.min = min
        self.max = max
        self.classifier = classifier
        self.regressor = regressor
    
    @property
    def coef_(self) -> pd.DataFrame:
        return pd.DataFrame({
            key: est.coef_.reshape(-1)
            for key, est in self.estimators.items()
            if "coef_" in vars(est)
        })
    
    @property
    def estimators(self) -> dict:
        return self.__estimators
    
    @staticmethod
    def noninflated_prob(*args) -> np.ndarray:
        """
        Given one or two mutually exclusive arrays of probabilities
            in order of x value (i.e. prob(x=0) then/or prob(x=1)),
            this calculates the remaining probability 
        """
        if len(args) == 0:
            raise ValueError(f"Min or Max probability required")
        if any([(a<0).any() or (a>1).any() for a in args if a is not None]):
            raise ValueError(f"Non-probability entered")
        if len(args) == 1:
            return 1 - args[0]
        pmin, pmax = args[:2]
        pnotmax = 1-pmax
        condl = pmin/pnotmax # Mutual exclusivity
        return (1-condl)*pnotmax
    
    def __get_prob_args(self, *args, **kwargs) -> tuple:
        inflations = (self.__min is not None) + (self.__max is not None)
        p_min = None
        p_max = None
        assert len(args) + len(kwargs) == inflations, "Probability argument mismatch"
        argsout = []
        if self.__min is not None:
            p_min = kwargs.get('p_min', None)
            if p_min is None:
                assert len(args) > 0, "p_min is required for defined minimum"
                p_min = args[0]
                argsout.append(p_min)
        if self.__max is not None:
            p_max = kwargs.get('p_max', None)
            if p_max is None:
                assert len(args) > 0, "p_max is required for defined maximum"
                p_max = args[-1]
                argsout.append(p_max)
        return tuple(argsout)
    
    def __get_probs(
            self,
            *args,
            **kwargs
    ) -> np.ndarray:
        args = self.__get_prob_args(*args, **kwargs)
        probs = self.noninflated_prob(*args)
        p_min = None if self.__min is None else args[0]
        p_max = None if self.__max is None else args[-1]
        if p_min is not None:
            probs = np.concatenate((
                p_min.reshape((len(p_min),1)),
                probs.reshape((len(p_min),1))
            ), axis=1)
        if p_max is not None:
            probs = np.concatenate((
                probs.reshape((len(p_max),1)),
                p_max.reshape((len(p_max),1))
            ), axis=1)
        return probs
    
    def __calc(self, y_reg: np.ndarray, probs: np.ndarray) -> np.ndarray:
        values = np.clip(y_reg, self.__min, self.__max).copy()
        n = len(values)
        values = values.reshape((n, 1))
        if self.__min is not None:
            min_ = np.repeat(self.__min, n).reshape((n, 1))
            values = np.concatenate((min_, values), axis=1)
        if self.__max is not None:
            max_ = np.repeat(self.__max, n).reshape((n, 1))
            values = np.concatenate((values, max_), axis=1)
        return np.sum(values * probs, axis=1)
    
    def fit(self, X: np.ndarray | pd.DataFrame, y: np.ndarray | pd.Series):
        y_between = np.repeat(True, len(y))
        if self.__min is not None:
            y_min = (y == self.__min)
            y_between &= ~y_min
            self.estimators['min'] = (
                clone(self.__classifier)
                .fit(X, y_min.astype(int))
            )
        if self.__max is not None:
            y_max = (y == self.__max)
            y_between &= ~y_max
            self.estimators['max'] = (
                clone(self.__classifier)
                .fit(X, y_max.astype(int))
            )
        self.estimators['regressor'] = (
            clone(self.__regressor)
            .fit(X[y_between], y[y_between])
        )
        self.is_fitted_ = True
        return self
    
    def predict_proba(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        probs = None
        if self.__min is not None:
            print("Adding min probabilities")
            probs = self.estimators['min'].predict_proba(X)[:,::-1]
        if self.__max is not None:
            print("Adding max probabilities")
            maxprob = self.estimators['max'].predict_proba(X)
            if probs is not None:
                probs[:,-1] *= maxprob[:,0]
                return np.concatenate((probs, maxprob[:,1].reshape(-1,1)), axis=1)
            probs = maxprob
        assert probs is not None, "Neither min nor max is defined"
        return probs
    
    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        y_hat = self.estimators['regressor'].predict(X)
        return self.__calc(y_hat, self.predict_proba(X))


class LowCountEncoder(BaseEstimator, TransformerMixin):
    def __init__(
            self,
            max_cat_count: int = 30,
            replace_with: str = 'other',
            log: bool = False
    ):
        self.max_cat_count = max_cat_count
        self.replace_with = replace_with
        self.log = log
        self.elbows = []
        self.value_counts = []
        
    @staticmethod
    def vert_elbow(x: np.ndarray, y: np.ndarray | None = None) -> int:
        if y is None:
            y = np.array(x)
            x = np.array(range(len(y)))
        else:
            y = np.array(y)
            x = np.array(x)
        xy = np.array([[x[0],x[-1]], [y[0], y[-1]]])
        y2 = np.interp(x, *xy)
        return x[np.argmax(np.abs(y2-y))]
    
    def get_elbow_cats(self, cat: np.ndarray):
        cats, vcs = np.unique(cat, return_counts=True)
        if len(cats) < self.max_cat_count:
            return cats
        if self.log: vcs = np.log(vcs)
        vcs_idx = np.argsort(vcs)
        self.value_counts.append(pd.Series(vcs[vcs_idx], index=cats[vcs_idx]))
        elbow = self.vert_elbow(vcs[vcs_idx])
        self.elbows.append(elbow)
        idx = max([len(cats)-self.max_cat_count, elbow])
        hinge = vcs_idx[idx:]
        return cats[hinge]
    
    def process_cats(self, cat: np.ndarray, keeps: np.ndarray):
        return np.where(np.isin(cat, keeps), cat, self.replace_with)
    
    def fit(self, X: pd.DataFrame | np.ndarray, y=None):
        self.__keeps = dict()
        if type(X) is pd.DataFrame:
            self.__columns = X.columns
            X = X.values
        else:
            self.__columns = ['c_'+str(i) for i in range(X.shape[1])]
        for c_i, vector in enumerate(X.T):
            self.__keeps[self.__columns[c_i]] = self.get_elbow_cats(vector)
        self.fit_ = True
        return self
    
    def get_feature_names_out(self, input_features=None):
        if not hasattr(self, 'fit_'):
            raise NotFittedError("LowCountEncoder not fit")
        return list(self.__columns)
    
    def transform(self, X: pd.DataFrame | np.ndarray):
        X = X.copy()
        newX = []
        if type(X) is pd.DataFrame:
            X = X.values
        for c_i, vector in enumerate(X.T):
            col = self.__columns[c_i]
            keeps = self.__keeps[col]
            newX.append(self.process_cats(vector, keeps))
        return pd.DataFrame(newX, index=self.__columns).T


class TriangularGridSearch(BaseEstimator, TransformerMixin):
    """
    This is unfinished and not yet functional
    """
    def __init__(
            self,
            pipe,
            param_grid: dict[str, Sequence],
            n_scans: int = 5,
            verbose: bool = False
    ) -> None:
        self.pipe = pipe
        self.param_grid = param_grid
        self.orig_params = {
            k: list(v) for k,v in param_grid.items() if k in self.valid_params
        }
        self.params = {
            k: list(v) for k,v in param_grid.items() if k in self.valid_params
        }
        self.n_scans = n_scans
        self.verbose = verbose
    
    @property
    def estimator(self):
        if type(self.pipe) is Pipeline:
            return self.pipe[-1]
        return self.pipe
    
    @property
    def valid_params(self) -> list:
        keys = list(
            inspect
            .signature(self.estimator.__init__)
            .parameters
            .keys()
        )
        return keys
    
    @staticmethod
    def process_list(the_list: list, value, verbose: bool = False) -> list:
        ll = the_list.copy()
        if len(ll) == 1:
            return ll
        diffs = list(map(lambda x: round(np.abs(x-value), 6), ll))
        if len(diffs) > len(set(diffs)):
            return ll
        ll.sort(key=lambda x: np.abs(x-value))
        if verbose: print(f"Removing item: {ll.pop()}")
        return ll
    
    def update_params(self, **params):
        for key in params.keys():
            params[key] = self.process_list(self.params[key], params[key])
    
    def triangulate(self, X, y):
        ...
    