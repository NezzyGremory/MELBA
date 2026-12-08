"""Model inspection tools that work on any fitted estimator with ``predict``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .core.validation import as_features, as_target, validate_random_state
from .model_selection import SCORERS


def permutation_importance(
    model: Any,
    X: object,
    y: object,
    *,
    scoring: str = "r2",
    n_repeats: int = 5,
    random_state: int | None = None,
) -> pd.DataFrame:
    """Measure how much the score worsens when each feature column is shuffled.

    Returns a DataFrame with ``feature``, ``importance_mean`` and
    ``importance_std``, largest first. Importance is the drop in score (for
    ``r2``) or the rise in error (for ``mae``, ``mse``, ``rmse``). Use held-out
    data; the result describes the fitted model, not a causal effect.
    """
    if scoring not in SCORERS:
        raise ValueError(f"scoring must be one of {tuple(SCORERS)}; got {scoring!r}.")
    if isinstance(n_repeats, bool) or not isinstance(n_repeats, int) or n_repeats < 1:
        raise ValueError("n_repeats must be a positive integer.")
    scorer, higher_is_better = SCORERS[scoring]

    columns = getattr(X, "columns", None)
    features = as_features(X)
    target = as_target(y)
    if features.shape[0] != target.size:
        raise ValueError("X and y must contain the same number of samples.")
    names = (
        [str(name) for name in columns]
        if columns is not None
        else [f"x{index}" for index in range(features.shape[1])]
    )

    generator = np.random.default_rng(validate_random_state(random_state))
    baseline = scorer(target, model.predict(features))
    means, stds = [], []
    for column in range(features.shape[1]):
        drops = []
        for _ in range(n_repeats):
            shuffled = features.copy()
            shuffled[:, column] = generator.permutation(shuffled[:, column])
            score = scorer(target, model.predict(shuffled))
            drops.append(baseline - score if higher_is_better else score - baseline)
        means.append(float(np.mean(drops)))
        stds.append(float(np.std(drops)))

    table = pd.DataFrame({"feature": names, "importance_mean": means, "importance_std": stds})
    return table.sort_values("importance_mean", ascending=False, kind="stable").reset_index(
        drop=True
    )
