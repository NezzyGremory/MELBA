import json

import numpy as np
import pandas as pd
import pytest

from melba import MELBA


def make_frame(sample_count=150, seed=6):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "price": rng.uniform(10, 50, sample_count),
            "promo": rng.uniform(0, 20, sample_count),
            "noise": rng.normal(size=sample_count),
        }
    )
    target = 300 - 4 * frame["price"] + 3 * frame["promo"] + rng.normal(0, 1, sample_count)
    return frame, target


def test_get_and_set_params_round_trip():
    model = MELBA(solver="adam", batch_size=16)
    params = model.get_params()

    assert params["solver"] == "adam"
    assert params["batch_size"] == 16
    assert MELBA(**params).get_params() == params

    model.set_params(epochs=12, momentum=0.5)
    assert model.epochs == 12 and model.momentum == 0.5


def test_set_params_validates_and_clears_fitted_state():
    frame, target = make_frame()
    model = MELBA(epochs=20).fit(frame, target)

    with pytest.raises(ValueError, match="Unknown"):
        model.set_params(depth=3)
    with pytest.raises(ValueError):
        model.set_params(solver="newton")

    model.set_params(epochs=30)
    assert model.is_fitted_ is False


def test_repr_lists_only_changed_parameters():
    assert repr(MELBA()) == "MELBA()"
    assert repr(MELBA(solver="sgd", epochs=5)) == "MELBA(epochs=5, solver='sgd')"


def test_dataframe_column_names_are_recorded_and_checked():
    frame, target = make_frame()
    model = MELBA(epochs=50).fit(frame, target)

    assert list(model.feature_names_in_) == ["price", "promo", "noise"]
    assert model.predict(frame.to_numpy()).shape == (len(frame),)
    with pytest.raises(ValueError, match="columns must match"):
        model.predict(frame[["promo", "price", "noise"]])


def test_terms_coefficients_and_summary_align():
    frame, target = make_frame()
    model = MELBA(epochs=300).fit(frame, target)

    names = model.term_names_
    assert names[:3] == ["price", "promo", "noise"]
    assert "price^2" in names and "price*promo" in names
    assert len(names) == model.coef_.size == 9
    summary = model.summary()
    assert list(summary.columns) == ["term", "coefficient"]
    assert summary["coefficient"].abs().is_monotonic_decreasing


def test_feature_importances_rank_the_driving_features():
    frame, target = make_frame()
    model = MELBA(epochs=1500, quadratic_terms=False).fit(frame, target)
    importances = model.feature_importances_

    assert importances.sum() == pytest.approx(1.0)
    assert importances[0] > importances[1] > importances[2]


def test_unnamed_inputs_get_default_names():
    model = MELBA(epochs=10).fit([[1.0, 2.0], [2.0, 1.0], [3.0, 5.0]], [1.0, 2.0, 3.0])

    assert model.feature_names_in_ is None
    assert model.term_names_[:2] == ["x0", "x1"]


def test_interpretation_requires_fitted_model():
    with pytest.raises(RuntimeError, match="fitted"):
        MELBA().feature_importances_


def test_score_equals_evaluate_r2():
    frame, target = make_frame()
    model = MELBA(epochs=100).fit(frame, target)

    assert model.score(frame, target) == model.evaluate(frame, target)["r2"]


def test_save_and_load_reproduce_predictions(tmp_path):
    frame, target = make_frame()
    model = MELBA(solver="sgd", epochs=30, early_stopping=True, random_state=3).fit(
        frame, target
    )
    path = tmp_path / "model.json"
    model.save(path)
    loaded = MELBA.load(path)

    np.testing.assert_array_equal(loaded.predict(frame), model.predict(frame))
    assert loaded.get_params() == model.get_params()
    assert list(loaded.feature_names_in_) == list(model.feature_names_in_)
    assert loaded.validation_loss_history_ == model.validation_loss_history_
    assert loaded.best_iteration_ == model.best_iteration_
    assert json.loads(path.read_text())["format"] == "melba-model"


def test_save_requires_fitted_model(tmp_path):
    with pytest.raises(RuntimeError, match="fitted"):
        MELBA().save(tmp_path / "model.json")


@pytest.mark.parametrize(
    "content",
    ["not json", json.dumps({"format": "other"}), json.dumps({"format": "melba-model", "format_version": 99})],
)
def test_load_rejects_foreign_files(tmp_path, content):
    path = tmp_path / "model.json"
    path.write_text(content)
    with pytest.raises(ValueError):
        MELBA.load(path)


def test_load_rejects_mismatched_shapes(tmp_path):
    frame, target = make_frame()
    path = tmp_path / "model.json"
    MELBA(epochs=5).fit(frame, target).save(path)
    document = json.loads(path.read_text())
    document["state"]["weights"] = document["state"]["weights"][:-1]
    path.write_text(json.dumps(document))

    with pytest.raises(ValueError, match="shapes"):
        MELBA.load(path)
