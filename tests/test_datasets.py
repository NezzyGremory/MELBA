import pandas as pd
import pytest

from melba import MELBA
from melba.datasets import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_business_sales,
    make_business_sales,
)
from melba.model_selection import train_test_split


def test_bundled_csv_matches_the_generator():
    loaded = load_business_sales()

    assert loaded.shape == (1000, 7)
    pd.testing.assert_frame_equal(loaded, make_business_sales(1000, random_state=42))


def test_return_X_y_splits_features_and_target():
    X, y = load_business_sales(return_X_y=True)

    assert list(X.columns) == list(FEATURE_COLUMNS)
    assert y.name == TARGET_COLUMN
    assert len(X) == len(y) == 1000


def test_generated_values_stay_in_documented_ranges():
    data = make_business_sales(500, random_state=1)

    assert data["price"].between(20, 80).all()
    assert data["promotion_budget"].between(0, 50).all()
    assert data["store_size"].between(100, 500).all()
    assert data["customer_rating"].between(3, 5).all()
    assert set(data["holiday_season"]) <= {0, 1}
    assert (data[TARGET_COLUMN] >= 0).all()


def test_generator_is_seeded():
    pd.testing.assert_frame_equal(make_business_sales(50, 3), make_business_sales(50, 3))
    assert not make_business_sales(50, 3).equals(make_business_sales(50, 4))


@pytest.mark.parametrize("kwargs", [{"n_samples": 0}, {"n_samples": 2.5}, {"random_state": -1}])
def test_generator_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        make_business_sales(**kwargs)


def test_melba_learns_the_dataset():
    X, y = load_business_sales(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=7)
    model = MELBA(solver="adam", epochs=300, early_stopping=True, random_state=7)
    model.fit(X_train, y_train)

    assert model.score(X_test, y_test) > 0.88
    assert model.term_names_[int(abs(model.coef_).argmax())] == "price"
