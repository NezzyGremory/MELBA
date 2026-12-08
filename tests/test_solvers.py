import numpy as np
import pytest

from melba import MELBA
from melba.core.optimization import optimize_huber
from melba.core.solvers import train_huber


def make_data(sample_count=400, seed=3):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(sample_count, 3))
    y = 5.0 + 2.0 * X[:, 0] - 1.0 * X[:, 1] + 0.5 * X[:, 0] * X[:, 2]
    y += rng.normal(0, 0.1, size=sample_count)
    return X, y


def test_default_gd_path_matches_original_optimizer_exactly():
    rng = np.random.default_rng(1)
    design = rng.normal(size=(50, 3))
    target = rng.normal(size=50)
    settings = dict(
        learning_rate=0.5,
        epochs=40,
        tolerance=0.0,
        l2_penalty=0.01,
        huber_delta=1.345,
        random_state=5,
    )
    expected, history, _ = optimize_huber(design, target, **settings)
    result = train_huber(design, target, solver="gd", **settings)

    np.testing.assert_array_equal(result.weights, expected)
    assert result.loss_history == history


def test_manual_gd_loop_matches_original_optimizer_when_verbose(capsys):
    rng = np.random.default_rng(2)
    design = rng.normal(size=(30, 2))
    target = rng.normal(size=30)
    settings = dict(
        learning_rate=0.3,
        epochs=25,
        tolerance=0.0,
        l2_penalty=0.05,
        huber_delta=1.0,
        random_state=9,
    )
    expected, _, _ = optimize_huber(design, target, **settings)
    result = train_huber(design, target, solver="gd", verbose=True, **settings)

    np.testing.assert_allclose(result.weights, expected, rtol=1e-12, atol=1e-14)
    assert "epoch 1/25" in capsys.readouterr().out


@pytest.mark.parametrize("solver", ["gd", "sgd", "adam"])
def test_every_solver_fits_held_out_data(solver):
    X, y = make_data()
    epochs = 1500 if solver == "gd" else 150
    model = MELBA(solver=solver, epochs=epochs, random_state=4).fit(X[:300], y[:300])

    assert model.score(X[300:], y[300:]) > 0.98
    assert model.loss_history_[-1] < model.loss_history_[0]
    assert len(model.loss_history_) == model.n_iter_ + 1


@pytest.mark.parametrize("solver", ["sgd", "adam"])
def test_stochastic_solvers_are_reproducible_with_a_seed(solver):
    X, y = make_data(120)
    first = MELBA(solver=solver, epochs=20, random_state=8).fit(X, y)
    second = MELBA(solver=solver, epochs=20, random_state=8).fit(X, y)
    other = MELBA(solver=solver, epochs=20, random_state=9).fit(X, y)

    np.testing.assert_array_equal(first.weights_, second.weights_)
    assert not np.array_equal(first.weights_, other.weights_)


def test_sgd_and_adam_follow_different_paths():
    X, y = make_data(200)
    sgd = MELBA(solver="sgd", epochs=10, random_state=1).fit(X, y)
    adam = MELBA(solver="adam", epochs=10, random_state=1).fit(X, y)

    assert not np.allclose(sgd.weights_, adam.weights_)
    assert sgd.loss_history_ != adam.loss_history_


def test_batch_larger_than_data_is_full_batch():
    X, y = make_data(20)
    model = MELBA(solver="sgd", batch_size=1000, epochs=30, random_state=0).fit(X, y)

    assert model.is_fitted_


def test_early_stopping_restores_best_validation_weights():
    X, y = make_data(300)
    model = MELBA(
        solver="adam",
        epochs=2000,
        early_stopping=True,
        n_iter_no_change=5,
        validation_fraction=0.2,
        random_state=2,
    ).fit(X, y)

    history = model.validation_loss_history_
    assert model.stopped_early_ is True
    assert model.n_iter_ < 2000
    assert len(history) == model.n_iter_ + 1
    assert model.best_iteration_ == int(np.argmin(history))
    assert model.n_iter_ - model.best_iteration_ == 5


def test_early_stopping_requires_two_samples():
    with pytest.raises(ValueError, match="at least 2 samples"):
        MELBA(early_stopping=True).fit([[1.0]], [2.0])


def test_sgd_stays_finite_under_aggressive_settings():
    X, y = make_data(50)
    model = MELBA(
        solver="sgd",
        momentum=0.99,
        learning_rate=1.0,
        l2_penalty=0.0,
        huber_delta=1e6,
        epochs=200,
        batch_size=1,
    ).fit(X * 1e3, y * 1e3)

    assert np.isfinite(model.weights_).all()
    assert np.isfinite(model.predict(X * 1e3)).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"solver": "lbfgs"},
        {"batch_size": 0},
        {"batch_size": 2.5},
        {"momentum": 1.0},
        {"momentum": -0.1},
        {"early_stopping": "yes"},
        {"validation_fraction": 0.0},
        {"validation_fraction": 1.0},
        {"n_iter_no_change": 0},
        {"shuffle": 1},
        {"verbose": "loud"},
    ],
)
def test_invalid_training_options_raise(kwargs):
    with pytest.raises(ValueError):
        MELBA(**kwargs)
