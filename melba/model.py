"""Public MELBA business-data regression estimator."""

from __future__ import annotations

import json
from numbers import Integral, Real
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._version import __version__
from .core.solvers import SOLVERS, train_huber
from .core.validation import (
    as_features,
    as_target,
    validate_epochs,
    validate_positive_real,
    validate_random_state,
    validate_training_data,
)
from .evaluation.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from .utils.preprocessing import BusinessFeatureMap

_MODEL_FORMAT = "melba-model"
_MODEL_FORMAT_VERSION = 1


def _validate_bool(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean.")
    return bool(value)


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _validate_fraction(value: object, name: str, *, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number.")
    normalized = float(value)
    lower_ok = normalized >= 0.0 if allow_zero else normalized > 0.0
    if not np.isfinite(normalized) or not lower_ok or normalized >= 1.0:
        interval = "[0, 1)" if allow_zero else "(0, 1)"
        raise ValueError(f"{name} must be in the interval {interval}.")
    return normalized


def _column_names(X: object) -> np.ndarray | None:
    columns = getattr(X, "columns", None)
    if columns is None:
        return None
    names = list(columns)
    if not names or not all(isinstance(name, str) for name in names):
        return None
    return np.asarray(names, dtype=object)


class MELBA:
    """Fit a regularized Huber regression model to business data.

    By default, the model adds squared and pairwise feature terms to capture
    simple curvature and interactions. This is a classical quadratic feature
    regression formulation, not a claim of a new learning method.

    Training options:

    - ``solver``: ``"gd"`` (full-batch gradient descent, the default),
      ``"sgd"`` (mini-batch with momentum) or ``"adam"`` (mini-batch Adam).
    - ``batch_size``, ``shuffle``: mini-batch settings for ``sgd`` and ``adam``.
    - ``momentum``: heavy-ball momentum for ``sgd``, in ``[0, 1)``.
    - ``early_stopping``: hold out ``validation_fraction`` of the training rows,
      stop after ``n_iter_no_change`` epochs without validation improvement,
      and keep the best weights.
    - ``verbose``: print training progress about ten times per fit.

    ``learning_rate`` is a relative step in ``(0, 1]``. For ``gd`` and ``sgd``
    it is divided by a Lipschitz bound of the data; for ``adam`` the step size
    is ``learning_rate * 0.02``.
    """

    _PARAM_NAMES = (
        "learning_rate",
        "epochs",
        "tolerance",
        "random_state",
        "l2_penalty",
        "huber_delta",
        "quadratic_terms",
        "solver",
        "batch_size",
        "momentum",
        "early_stopping",
        "validation_fraction",
        "n_iter_no_change",
        "shuffle",
        "verbose",
    )

    def __init__(
        self,
        learning_rate: float = 0.5,
        epochs: int = 1000,
        tolerance: float = 1e-8,
        random_state: int | None = 42,
        l2_penalty: float = 0.01,
        huber_delta: float = 1.345,
        quadratic_terms: bool = True,
        solver: str = "gd",
        batch_size: int = 32,
        momentum: float = 0.9,
        early_stopping: bool = False,
        validation_fraction: float = 0.1,
        n_iter_no_change: int = 10,
        shuffle: bool = True,
        verbose: bool = False,
    ) -> None:
        self._set_validated_params(
            learning_rate=learning_rate,
            epochs=epochs,
            tolerance=tolerance,
            random_state=random_state,
            l2_penalty=l2_penalty,
            huber_delta=huber_delta,
            quadratic_terms=quadratic_terms,
            solver=solver,
            batch_size=batch_size,
            momentum=momentum,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            shuffle=shuffle,
            verbose=verbose,
        )
        self._reset_fitted_state()

    # ------------------------------------------------------------------ params
    def _set_validated_params(self, **params: Any) -> None:
        learning_rate = validate_positive_real(params["learning_rate"], "learning_rate")
        if learning_rate > 1.0:
            raise ValueError("learning_rate must be greater than 0 and at most 1.")
        solver = params["solver"]
        if solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}; got {solver!r}.")

        validated = {
            "learning_rate": learning_rate,
            "epochs": validate_epochs(params["epochs"]),
            "tolerance": validate_positive_real(
                params["tolerance"], "tolerance", allow_zero=True
            ),
            "random_state": validate_random_state(params["random_state"]),
            "l2_penalty": validate_positive_real(
                params["l2_penalty"], "l2_penalty", allow_zero=True
            ),
            "huber_delta": validate_positive_real(params["huber_delta"], "huber_delta"),
            "quadratic_terms": _validate_bool(params["quadratic_terms"], "quadratic_terms"),
            "solver": solver,
            "batch_size": _validate_positive_int(params["batch_size"], "batch_size"),
            "momentum": _validate_fraction(params["momentum"], "momentum", allow_zero=True),
            "early_stopping": _validate_bool(params["early_stopping"], "early_stopping"),
            "validation_fraction": _validate_fraction(
                params["validation_fraction"], "validation_fraction", allow_zero=False
            ),
            "n_iter_no_change": _validate_positive_int(
                params["n_iter_no_change"], "n_iter_no_change"
            ),
            "shuffle": _validate_bool(params["shuffle"], "shuffle"),
            "verbose": _validate_bool(params["verbose"], "verbose"),
        }
        for name, value in validated.items():
            setattr(self, name, value)

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the constructor parameters as a dictionary."""
        return {name: getattr(self, name) for name in self._PARAM_NAMES}

    def set_params(self, **params: Any) -> "MELBA":
        """Validate and set constructor parameters; the fitted state is cleared."""
        unknown = set(params) - set(self._PARAM_NAMES)
        if unknown:
            raise ValueError(f"Unknown MELBA parameter(s): {sorted(unknown)}.")
        merged = {**self.get_params(), **params}
        self._set_validated_params(**merged)
        self._reset_fitted_state()
        return self

    def __repr__(self) -> str:
        defaults = MELBA.__init__.__defaults__ or ()
        changed = [
            f"{name}={getattr(self, name)!r}"
            for name, default in zip(self._PARAM_NAMES, defaults)
            if getattr(self, name) != default
        ]
        return f"MELBA({', '.join(changed)})"

    def _reset_fitted_state(self) -> None:
        self.is_fitted_ = False
        self.n_features_in_: int | None = None
        self.feature_names_in_: np.ndarray | None = None
        self.feature_map_: BusinessFeatureMap | None = None
        self.weights_: np.ndarray | None = None
        self.target_mean_: float | None = None
        self.target_scale_: float | None = None
        self.loss_history_: list[float] = []
        self.validation_loss_history_: list[float] = []
        self.loss_: float | None = None
        self.n_iter_: int = 0
        self.converged_: bool = False
        self.best_iteration_: int | None = None
        self.stopped_early_: bool = False

    # ------------------------------------------------------------- training
    def _split_validation(self, sample_count: int) -> tuple[np.ndarray, np.ndarray]:
        validation_count = int(round(self.validation_fraction * sample_count))
        validation_count = max(1, validation_count)
        if sample_count - validation_count < 1:
            raise ValueError(
                "early_stopping needs at least 2 samples so that both the training "
                "and validation parts are non-empty."
            )
        order = np.random.default_rng(self.random_state).permutation(sample_count)
        return order[validation_count:], order[:validation_count]

    def fit(self, X: object, y: object) -> "MELBA":
        """Validate data and optimize model parameters, then return ``self``."""
        features, target = validate_training_data(X, y)
        feature_names = _column_names(X)

        validation_rows = None
        train_rows = np.arange(features.shape[0])
        if self.early_stopping:
            train_rows, validation_rows = self._split_validation(features.shape[0])

        train_features = features[train_rows]
        train_target = target[train_rows]
        feature_map = BusinessFeatureMap(self.quadratic_terms)
        mapped = feature_map.fit_transform(train_features)

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            target_mean = float(np.mean(train_target))
            target_scale = float(np.std(train_target))
        if not np.isfinite(target_mean) or not np.isfinite(target_scale):
            raise ValueError("y values are too large to normalize safely.")
        if target_scale <= np.finfo(float).eps:
            target_scale = 1.0
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            normalized_target = (train_target - target_mean) / target_scale
        if not np.isfinite(normalized_target).all():
            raise ValueError("y values are too large to normalize safely.")

        validation = None
        if validation_rows is not None:
            validation_design = feature_map.transform(features[validation_rows])
            validation_target = (target[validation_rows] - target_mean) / target_scale
            validation = (validation_design, validation_target)

        result = train_huber(
            mapped,
            normalized_target,
            solver=self.solver,
            learning_rate=self.learning_rate,
            epochs=self.epochs,
            tolerance=self.tolerance,
            l2_penalty=self.l2_penalty,
            huber_delta=self.huber_delta,
            random_state=self.random_state,
            batch_size=self.batch_size,
            momentum=self.momentum,
            shuffle=self.shuffle,
            validation=validation,
            n_iter_no_change=self.n_iter_no_change,
            verbose=self.verbose,
        )

        self.feature_map_ = feature_map
        self.weights_ = result.weights
        self.target_mean_ = target_mean
        self.target_scale_ = target_scale
        self.n_features_in_ = features.shape[1]
        self.feature_names_in_ = feature_names
        self.loss_history_ = result.loss_history
        self.validation_loss_history_ = result.validation_history
        self.loss_ = result.loss_history[-1]
        self.n_iter_ = len(result.loss_history) - 1
        self.converged_ = result.converged
        self.best_iteration_ = result.best_iteration
        self.stopped_early_ = result.stopped_early
        self.is_fitted_ = True
        return self

    # ------------------------------------------------------------ inference
    def _check_fitted(self) -> None:
        if not self.is_fitted_ or self.feature_map_ is None or self.weights_ is None:
            raise RuntimeError("MELBA must be fitted before calling this method.")

    def _check_columns(self, X: object) -> None:
        if self.feature_names_in_ is None:
            return
        names = _column_names(X)
        if names is not None and list(names) != list(self.feature_names_in_):
            raise ValueError(
                "X columns must match the columns used for training, in the same order; "
                f"expected {list(self.feature_names_in_)}, got {list(names)}."
            )

    def predict(self, X: object) -> np.ndarray:
        """Predict target values for one or more feature rows."""
        if not self.is_fitted_ or self.feature_map_ is None or self.weights_ is None:
            raise RuntimeError("MELBA must be fitted before calling predict.")
        self._check_columns(X)
        features = as_features(X)
        mapped = self.feature_map_.transform(features)
        design = np.column_stack((np.ones(features.shape[0]), mapped))
        assert self.target_mean_ is not None and self.target_scale_ is not None
        with np.errstate(over="ignore", invalid="ignore"):
            predictions = design @ self.weights_ * self.target_scale_ + self.target_mean_
        if not np.isfinite(predictions).all():
            raise ValueError("Prediction produced nonfinite values; check the input scale.")
        return predictions

    def evaluate(self, X: object, y: object) -> dict[str, float]:
        """Return MAE, MSE, RMSE, and R-squared on the supplied data."""
        actual = as_target(y)
        predictions = self.predict(X)
        if actual.size != predictions.size:
            raise ValueError(
                "X and y must contain the same number of samples; "
                f"got {predictions.size} and {actual.size}."
            )
        return {
            "mae": mean_absolute_error(actual, predictions),
            "mse": mean_squared_error(actual, predictions),
            "rmse": root_mean_squared_error(actual, predictions),
            "r2": r2_score(actual, predictions),
        }

    def score(self, X: object, y: object) -> float:
        """Return R-squared on the supplied data."""
        return self.evaluate(X, y)["r2"]

    # -------------------------------------------------------- interpretation
    def _input_names(self) -> list[str]:
        if self.feature_names_in_ is not None:
            return [str(name) for name in self.feature_names_in_]
        assert self.n_features_in_ is not None
        return [f"x{index}" for index in range(self.n_features_in_)]

    @property
    def intercept_(self) -> float:
        """Intercept in standardized-target units."""
        self._check_fitted()
        assert self.weights_ is not None
        return float(self.weights_[0])

    @property
    def coef_(self) -> np.ndarray:
        """Coefficients of the standardized terms, in standardized-target units."""
        self._check_fitted()
        assert self.weights_ is not None
        return self.weights_[1:].copy()

    @property
    def term_names_(self) -> list[str]:
        """Names of the model terms, aligned with ``coef_``."""
        self._check_fitted()
        assert self.feature_map_ is not None
        return self.feature_map_.term_names(self._input_names())

    @property
    def feature_importances_(self) -> np.ndarray:
        """Share of absolute standardized coefficient mass per input feature.

        A squared term counts fully toward its feature; an interaction term is
        split equally between its two features. The values sum to 1 unless all
        coefficients are zero. They describe the fitted model, not causality.
        """
        self._check_fitted()
        assert self.feature_map_ is not None and self.n_features_in_ is not None
        importances = np.zeros(self.n_features_in_)
        for term, coefficient in zip(self.feature_map_.term_inputs(), np.abs(self.coef_)):
            unique = set(term)
            for index in unique:
                importances[index] += coefficient / len(unique)
        total = float(np.sum(importances))
        return importances / total if total > 0 else importances

    def summary(self) -> pd.DataFrame:
        """Return a table of terms and standardized coefficients, largest first."""
        self._check_fitted()
        table = pd.DataFrame({"term": self.term_names_, "coefficient": self.coef_})
        order = np.argsort(-np.abs(table["coefficient"].to_numpy()), kind="stable")
        return table.iloc[order].reset_index(drop=True)

    # ---------------------------------------------------------- persistence
    def save(self, path: str | PathLike[str]) -> None:
        """Write the fitted model to a JSON file that :meth:`load` can read."""
        self._check_fitted()
        feature_map = self.feature_map_
        assert feature_map is not None and self.weights_ is not None
        assert feature_map.input_mean_ is not None and feature_map.input_scale_ is not None
        assert feature_map.term_mean_ is not None and feature_map.term_scale_ is not None
        state = {
            "n_features_in": self.n_features_in_,
            "feature_names_in": (
                None if self.feature_names_in_ is None else list(self.feature_names_in_)
            ),
            "input_mean": feature_map.input_mean_.tolist(),
            "input_scale": feature_map.input_scale_.tolist(),
            "term_mean": feature_map.term_mean_.tolist(),
            "term_scale": feature_map.term_scale_.tolist(),
            "weights": self.weights_.tolist(),
            "target_mean": self.target_mean_,
            "target_scale": self.target_scale_,
            "loss_history": [float(value) for value in self.loss_history_],
            "validation_loss_history": [float(v) for v in self.validation_loss_history_],
            "n_iter": self.n_iter_,
            "converged": self.converged_,
            "best_iteration": self.best_iteration_,
            "stopped_early": self.stopped_early_,
        }
        document = {
            "format": _MODEL_FORMAT,
            "format_version": _MODEL_FORMAT_VERSION,
            "melba_version": __version__,
            "params": self.get_params(),
            "state": state,
        }
        Path(path).write_text(json.dumps(document, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | PathLike[str]) -> "MELBA":
        """Read a model written by :meth:`save`."""
        try:
            document = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not a MELBA model file.") from exc
        if not isinstance(document, dict) or document.get("format") != _MODEL_FORMAT:
            raise ValueError(f"{path} is not a MELBA model file.")
        if document.get("format_version") != _MODEL_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported MELBA model format version {document.get('format_version')!r}."
            )
        try:
            model = cls(**document["params"])
            state = document["state"]
            count = int(state["n_features_in"])
            feature_map = BusinessFeatureMap(model.quadratic_terms)
            feature_map.n_features_in_ = count
            feature_map.input_mean_ = np.asarray(state["input_mean"], dtype=float)
            feature_map.input_scale_ = np.asarray(state["input_scale"], dtype=float)
            feature_map.term_mean_ = np.asarray(state["term_mean"], dtype=float)
            feature_map.term_scale_ = np.asarray(state["term_scale"], dtype=float)
            weights = np.asarray(state["weights"], dtype=float)
            term_count = len(feature_map.term_inputs())
            shapes_ok = (
                feature_map.input_mean_.shape == (count,)
                and feature_map.input_scale_.shape == (count,)
                and feature_map.term_mean_.shape == (term_count,)
                and feature_map.term_scale_.shape == (term_count,)
                and weights.shape == (term_count + 1,)
            )
            if not shapes_ok:
                raise ValueError("array shapes do not match the feature count")
            names = state["feature_names_in"]
            if names is not None and len(names) != count:
                raise ValueError("feature name count does not match the feature count")
            model.feature_map_ = feature_map
            model.weights_ = weights
            model.n_features_in_ = count
            model.feature_names_in_ = None if names is None else np.asarray(names, dtype=object)
            model.target_mean_ = float(state["target_mean"])
            model.target_scale_ = float(state["target_scale"])
            model.loss_history_ = [float(value) for value in state["loss_history"]]
            model.validation_loss_history_ = [
                float(value) for value in state["validation_loss_history"]
            ]
            model.loss_ = model.loss_history_[-1] if model.loss_history_ else None
            model.n_iter_ = int(state["n_iter"])
            model.converged_ = bool(state["converged"])
            model.best_iteration_ = state["best_iteration"]
            model.stopped_early_ = bool(state["stopped_early"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path} is not a valid MELBA model file: {exc}") from exc
        model.is_fitted_ = True
        return model
