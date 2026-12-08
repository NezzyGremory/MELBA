"""Synthetic business datasets for training and demonstrating MELBA.

All values are generated. They are not observations from a real company and
say nothing about real-world accuracy.
"""

from .business_sales import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_business_sales,
    make_business_sales,
)

__all__ = [
    "FEATURE_COLUMNS",
    "TARGET_COLUMN",
    "load_business_sales",
    "make_business_sales",
]
