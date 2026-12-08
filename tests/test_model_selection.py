import numpy as np
import pandas as pd
import pytest

from melba import MELBA
from melba.inspection import permutation_importance
from melba.model_selection import GridSearchCV, KFold, clone, cross_validate, train_test_split


def make_data(sample_count=120, seed=11):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(sample_count, 3))
    y = 3 * X[:, 0] - 2 * X[:, 1] + rng.normal(0, 0.05, sample_count)
    return X, y


def test_train_test_split_sizes_and_reproducibility():
    X, y = make_data(100)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1)

    assert X_train.shape == (75, 3) and X_test.shape == (25, 3)
    assert y_train.shape == (75,) and y_test.shape == (25,)
    again = train_test_split(X, y, test_size=0.25, random_state=1)
    np.testing.assert_array_equal(again[1], X_test)


def test_train_test_split_keeps_pandas_types():
    frame = pd.DataFrame({"a": range(10), "b": range(10, 20)})
    target = pd.Series(range(10))
    X_train, X_test, y_train, y_test = train_test_split(frame, target, test_size=3, random_state=0)

    assert isinstance(X_train, pd.DataFrame) and isinstance(y_test, pd.Series)
    assert len(X_test) == 3
    assert list(X_test.index) == list(y_test.index)


@pytest.mark.parametrize("test_size", [0.0, 1.0, 0, 10, True, "half"])
def test_train_test_split_rejects_bad_sizes(test_size):
    with pytest.raises(ValueError):
        train_test_split(np.zeros((10, 1)), np.zeros(10), test_size=test_size)


def test_kfold_covers_every_row_exactly_once():
    folds = list(KFold(4, random_state=0).split(np.zeros((10, 1))))
    tested = np.concatenate([test for _, test in folds])

    assert len(folds) == 4
    assert sorted(tested) == list(range(10))
    for train, test in folds:
        assert set(train).isdisjoint(test)
        assert len(train) + len(test) == 10


def test_kfold_rejects_bad_configuration():
    with pytest.raises(ValueError):
        KFold(1)
    with pytest.raises(ValueError, match="Cannot make"):
        list(KFold(5).split(np.zeros((3, 1))))


def test_clone_copies_parameters_not_fitted_state():
    X, y = make_data()
    model = MELBA(epochs=10, solver="sgd").fit(X, y)
    copy = clone(model)

    assert copy.get_params() == model.get_params()
    assert copy.is_fitted_ is False


def test_cross_validate_returns_one_score_per_fold():
    X, y = make_data()
    results = cross_validate(MELBA(epochs=400), X, y, cv=4, random_state=0)

    assert set(results) == {"test_mae", "test_mse", "test_rmse", "test_r2", "train_r2", "fit_time"}
    assert all(values.shape == (4,) for values in results.values())
    assert results["test_r2"].mean() > 0.95


def test_grid_search_picks_the_better_configuration():
    X, y = make_data()
    search = GridSearchCV(
        MELBA(),
        {"epochs": [2, 400], "quadratic_terms": [False, True]},
        cv=3,
        random_state=0,
    ).fit(X, y)

    assert search.best_params_["epochs"] == 400
    assert len(search.cv_results_) == 4
    assert search.cv_results_["mean_score"].is_monotonic_decreasing
    assert search.best_estimator_.is_fitted_
    assert search.predict(X[:2]).shape == (2,)


def test_grid_search_error_metrics_prefer_lower_values():
    X, y = make_data()
    search = GridSearchCV(MELBA(), {"epochs": [2, 400]}, cv=3, scoring="rmse", refit=False).fit(X, y)

    assert search.best_params_ == {"epochs": 400}
    assert search.cv_results_["mean_score"].is_monotonic_increasing
    with pytest.raises(RuntimeError):
        search.predict(X)


@pytest.mark.parametrize(
    "grid,scoring",
    [({}, "r2"), ({"epochs": []}, "r2"), ({"epochs": "abc"}, "r2"), ({"epochs": [1]}, "auc")],
)
def test_grid_search_rejects_bad_configuration(grid, scoring):
    with pytest.raises(ValueError):
        GridSearchCV(MELBA(), grid, scoring=scoring)


def test_permutation_importance_finds_the_informative_features():
    X, y = make_data(200)
    frame = pd.DataFrame(X, columns=["strong", "medium", "unused"])
    model = MELBA(epochs=800, quadratic_terms=False).fit(frame, y)
    table = permutation_importance(model, frame, y, n_repeats=3, random_state=0)

    assert list(table["feature"]) == ["strong", "medium", "unused"]
    assert table.loc[2, "importance_mean"] < 0.01


def test_permutation_importance_validates_inputs():
    X, y = make_data(30)
    model = MELBA(epochs=5).fit(X, y)
    with pytest.raises(ValueError):
        permutation_importance(model, X, y, scoring="auc")
    with pytest.raises(ValueError):
        permutation_importance(model, X, y, n_repeats=0)
