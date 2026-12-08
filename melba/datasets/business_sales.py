"""A synthetic retail sales dataset shaped for MELBA's regression and economics tools."""

from __future__ import annotations

from importlib import resources
from numbers import Integral

import numpy as np
import pandas as pd

FEATURE_COLUMNS: tuple[str, ...] = (
    "price",
    "competitor_price",
    "promotion_budget",
    "store_size",
    "customer_rating",
    "holiday_season",
)
TARGET_COLUMN = "units_sold"

_DATA_FILE = "business_sales.csv"


def make_business_sales(
    n_samples: int = 1000,
    random_state: int | None = 42,
) -> pd.DataFrame:
    """Generate a synthetic weekly sales table for one product.

    Each row is one store-week. Columns:

    - ``price``: selling price per unit (currency units, 20 to 80).
    - ``competitor_price``: a competitor's price for a similar product.
    - ``promotion_budget``: weekly promotion spend in thousands (0 to 50).
    - ``store_size``: sales floor area in square metres (100 to 500).
    - ``customer_rating``: average customer rating (3.0 to 5.0).
    - ``holiday_season``: 1 during holiday weeks, otherwise 0.
    - ``units_sold``: the target, whole units sold that week.

    The target follows a demand curve that falls with price, rises with the
    competitor's price, and shows diminishing returns to promotion, plus a
    price-promotion interaction, Gaussian noise, and about 2% outlier weeks.
    Those shapes are the ones MELBA's quadratic terms and Huber loss handle.
    Values are rounded so the table round-trips through CSV exactly.
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, Integral) or n_samples <= 0:
        raise ValueError("n_samples must be a positive integer.")
    if random_state is not None and (
        isinstance(random_state, bool)
        or not isinstance(random_state, Integral)
        or random_state < 0
    ):
        raise ValueError("random_state must be a non-negative integer or None.")

    count = int(n_samples)
    rng = np.random.default_rng(random_state)

    price = np.round(rng.uniform(20.0, 80.0, count), 2)
    competitor_price = np.round(
        np.clip(price * rng.uniform(0.8, 1.2, count) + rng.normal(0.0, 3.0, count), 15.0, 95.0),
        2,
    )
    promotion_budget = np.round(rng.uniform(0.0, 50.0, count), 2)
    store_size = np.round(rng.uniform(100.0, 500.0, count)).astype(int)
    customer_rating = np.round(np.clip(rng.normal(4.1, 0.4, count), 3.0, 5.0), 1)
    holiday_season = (rng.uniform(0.0, 1.0, count) < 0.2).astype(int)

    expected = (
        220.0
        - 3.2 * price
        + 1.8 * competitor_price
        + 5.5 * promotion_budget
        - 0.06 * promotion_budget**2
        - 0.03 * price * promotion_budget
        + 0.25 * store_size
        + 30.0 * (customer_rating - 4.0)
        + 55.0 * holiday_season
    )
    noise = rng.normal(0.0, 12.0, count)
    outlier = rng.uniform(0.0, 1.0, count) < 0.02
    shock = rng.choice([-1.0, 1.0], size=count) * rng.uniform(80.0, 200.0, count)
    noise = np.where(outlier, noise + shock, noise)
    units_sold = np.round(np.clip(expected + noise, 0.0, None)).astype(int)

    return pd.DataFrame(
        {
            "price": price,
            "competitor_price": competitor_price,
            "promotion_budget": promotion_budget,
            "store_size": store_size,
            "customer_rating": customer_rating,
            "holiday_season": holiday_season,
            TARGET_COLUMN: units_sold,
        }
    )


def load_business_sales(
    return_X_y: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.Series]:
    """Load the bundled 1,000-row synthetic sales table.

    The file equals ``make_business_sales(n_samples=1000, random_state=42)``.
    With ``return_X_y=True`` the result is ``(X, y)``: the six feature columns
    and the ``units_sold`` target.
    """
    try:
        source = resources.files(__package__) / "data" / _DATA_FILE
        with source.open("r", encoding="utf-8") as handle:
            data = pd.read_csv(handle)
    except (FileNotFoundError, ModuleNotFoundError) as exc:
        raise FileNotFoundError(
            f"The bundled {_DATA_FILE} file is missing; "
            "use make_business_sales() to generate the same table."
        ) from exc
    if return_X_y:
        return data[list(FEATURE_COLUMNS)], data[TARGET_COLUMN]
    return data
