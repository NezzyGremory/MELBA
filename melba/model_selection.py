"""Data splitting, cross-validation, and hyperparameter search."""

from __future__ import annotations

import itertools
import time
from numbers import Integral, Real
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

from .core.validation import validate_random_state
from .evaluation.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)

SCORERS = {
    "r2": (r2_score, True),
    "mae": (mean_absolute_error, False),
    "mse": (mean_squared_error, False),
    "rmse": (root_mean_squared_error, False),
}


def _sample_count(values: object) -> int:
    if hasattr(values, "shape"):
        return int(values.shape[0])  # type: ignore[union-attr]
    return len(values)  # type: ignore[arg-type]


def _take(values: object, rows: np.ndarray) -> Any:
    """Select rows positionally from an array, list, DataFrame, or Series."""
    if hasattr(values, "iloc"):
        return values.iloc[rows]  # type: ignore[union-attr]
    return np.asarray(values)[rows]


def clone(estimator: Any) -> Any:
    """Return an unfitted copy of an estimator with the same parameters."""
    get_params = getattr(estimator, "get_params", None)
    if not callable(get_params):
        raise TypeError("estimator must provide get_params().")
    return type(estimator)(**get_params())


def train_test_split(
    X: object,
    y: object,
    *,
    test_size: float | int = 0.2,
    random_state: int | None = None,
    shuffle: bool = True,
) -> tuple[Any, Any, Any, Any]:
    """Split ``X`` and ``y`` into ``X_train, X_test, y_train, y_test``.

    ``test_size`` is a fraction in ``(0, 1)`` or a row count. DataFrames and
    Series keep their type and index.
    """
    count = _sample_count(X)
    if count != _sample_count(y):
        raise ValueError(
            "X and y must contain the same number of samples; "
            f"got {count} and {_sample_count(y)}."
        )
    if isinstance(test_size, bool):
        raise ValueError("test_size must be a fraction in (0, 1) or a positive row count.")
    if isinstance(test_size, Integral):
        test_count = int(test_size)
    elif isinstance(test_size, Real) and 0.0 < float(test_size) < 1.0:
        test_count = int(np.ceil(float(test_size) * count))
    else:
        raise ValueError("test_size must be a fraction in (0, 1) or a positive row count.")
    if not 1 <= test_count < count:
        raise ValueError(
            f"test_size leaves {count - test_count} training and {test_count} test rows; "
            "both parts must be non-empty."
        )
    rows = (
        np.random.default_rng(validate_random_state(random_state)).permutation(count)
        if shuffle
        else np.arange(count)
    )
    test_rows, train_rows = rows[:test_count], rows[test_count:]
    return _take(X, train_rows), _take(X, test_rows), _take(y, train_rows), _take(y, test_rows)


class KFold:
    """K-fold cross-validation splitter that yields positional row indices."""

    def __init__(
        self,
        n_splits: int = 5,
        *,
        shuffle: bool = True,
        random_state: int | None = None,
    ) -> None:
        if isinstance(n_splits, bool) or not isinstance(n_splits, Integral) or n_splits < 2:
            raise ValueError("n_splits must be an integer of at least 2.")
        self.n_splits = int(n_splits)
        self.shuffle = bool(shuffle)
        self.random_state = validate_random_state(random_state)

    def split(self, X: object) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        count = _sample_count(X)
        if count < self.n_splits:
            raise ValueError(
                f"Cannot make {self.n_splits} folds from {count} samples."
            )
        rows = (
            np.random.default_rng(self.random_state).permutation(count)
            if self.shuffle
            else np.arange(count)
        )
        for fold in np.array_split(rows, self.n_splits):
            yield np.setdiff1d(rows, fold, assume_unique=True), fold


def _as_splitter(cv: int | KFold, random_state: int | None) -> KFold:
    if isinstance(cv, KFold):
        return cv
    return KFold(cv, shuffle=True, random_state=random_state)


def cross_validate(
    estimator: Any,
    X: object,
    y: object,
    *,
    cv: int | KFold = 5,
    random_state: int | None = None,
) -> dict[str, np.ndarray]:
    """Fit a fresh copy of ``estimator`` on each fold and score the held-out part.

    Returns arrays ``test_mae``, ``test_mse``, ``test_rmse``, ``test_r2``,
    ``train_r2`` and ``fit_time`` with one entry per fold.
    """
    splitter = _as_splitter(cv, random_state)
    results: dict[str, list[float]] = {
        "test_mae": [],
        "test_mse": [],
        "test_rmse": [],
        "test_r2": [],
        "train_r2": [],
        "fit_time": [],
    }
    for train_rows, test_rows in splitter.split(X):
        model = clone(estimator)
        X_train, y_train = _take(X, train_rows), _take(y, train_rows)
        started = time.perf_counter()
        model.fit(X_train, y_train)
        results["fit_time"].append(time.perf_counter() - started)
        metrics = model.evaluate(_take(X, test_rows), _take(y, test_rows))
        for name, value in metrics.items():
            results[f"test_{name}"].append(value)
        results["train_r2"].append(model.score(X_train, y_train))
    return {name: np.asarray(values) for name, values in results.items()}


class GridSearchCV:
    """Exhaustive search over parameter combinations scored by cross-validation.

    ``scoring`` is ``"r2"`` (higher is better) or one of ``"mae"``, ``"mse"``,
    ``"rmse"`` (lower is better). After :meth:`fit`, ``best_params_``,
    ``best_score_``, ``best_estimator_`` (refit on all rows when ``refit``),
    and ``cv_results_`` (a DataFrame, best first) are available.
    """

    def __init__(
        self,
        estimator: Any,
        param_grid: Mapping[str, Sequence[Any]],
        *,
        cv: int | KFold = 5,
        scoring: str = "r2",
        refit: bool = True,
        random_state: int | None = None,
    ) -> None:
        if scoring not in SCORERS:
            raise ValueError(f"scoring must be one of {tuple(SCORERS)}; got {scoring!r}.")
        if not isinstance(param_grid, Mapping) or not param_grid:
            raise ValueError("param_grid must be a non-empty mapping of name -> values.")
        for name, values in param_grid.items():
            if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
                raise ValueError(f"param_grid[{name!r}] must be a non-empty list of values.")
        self.estimator = estimator
        self.param_grid = {name: list(values) for name, values in param_grid.items()}
        self.cv = cv
        self.scoring = scoring
        self.refit = bool(refit)
        self.random_state = random_state

    def fit(self, X: object, y: object) -> "GridSearchCV":
        names = list(self.param_grid)
        higher_is_better = SCORERS[self.scoring][1]
        splitter = _as_splitter(self.cv, self.random_state)
        rows = []
        for combination in itertools.product(*(self.param_grid[name] for name in names)):
            params = dict(zip(names, combination))
            candidate = clone(self.estimator).set_params(**params)
            scores = cross_validate(candidate, X, y, cv=splitter)[f"test_{self.scoring}"]
            rows.append(
                {
                    "params": params,
                    **{f"param_{name}": value for name, value in params.items()},
                    "mean_score": float(np.mean(scores)),
                    "std_score": float(np.std(scores)),
                }
            )
        table = pd.DataFrame(rows).sort_values(
            "mean_score", ascending=not higher_is_better, kind="stable"
        )
        self.cv_results_ = table.reset_index(drop=True)
        best = self.cv_results_.iloc[0]
        self.best_params_: dict[str, Any] = dict(best["params"])
        self.best_score_ = float(best["mean_score"])
        if self.refit:
            self.best_estimator_ = clone(self.estimator).set_params(**self.best_params_)
            self.best_estimator_.fit(X, y)
        return self

    def predict(self, X: object) -> np.ndarray:
        if not hasattr(self, "best_estimator_"):
            raise RuntimeError("GridSearchCV must be fitted with refit=True before predict.")
        return self.best_estimator_.predict(X)
