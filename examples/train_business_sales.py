"""End-to-end MELBA workflow on the bundled 1,000-row synthetic sales dataset.

Steps: load data, split, compare solvers, cross-validate, tune with a grid
search, inspect the model, save and reload it, then turn the fitted model's
price response into a demand curve for the economics toolkit.
All data is synthetic; the numbers say nothing about a real business.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from melba import MELBA
from melba.datasets import load_business_sales
from melba.economics import DemandFunction, Elasticity
from melba.inspection import permutation_importance
from melba.model_selection import GridSearchCV, cross_validate, train_test_split


def main() -> None:
    X, y = load_business_sales(return_X_y=True)
    print(f"Dataset: {X.shape[0]} rows, features {list(X.columns)}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=7)

    print("\n1) Solver comparison on held-out rows")
    for params in (
        {"solver": "gd", "epochs": 1000},
        {"solver": "sgd", "epochs": 300, "early_stopping": True},
        {"solver": "adam", "epochs": 300, "early_stopping": True},
    ):
        model = MELBA(random_state=7, **params).fit(X_train, y_train)
        metrics = model.evaluate(X_test, y_test)
        print(
            f"   {params['solver']:>4}: R2={metrics['r2']:.3f}  MAE={metrics['mae']:.2f}"
            f"  epochs={model.n_iter_}  stopped_early={model.stopped_early_}"
        )

    print("\n2) 5-fold cross-validation (adam + early stopping)")
    base = MELBA(solver="adam", epochs=300, early_stopping=True, random_state=7)
    scores = cross_validate(base, X_train, y_train, cv=5, random_state=7)
    print(f"   R2 = {scores['test_r2'].mean():.3f} +/- {scores['test_r2'].std():.3f}")

    print("\n3) Grid search")
    search = GridSearchCV(
        base,
        {"l2_penalty": [0.0, 0.01, 0.1], "huber_delta": [0.5, 1.345, 3.0]},
        cv=3,
        random_state=7,
    ).fit(X_train, y_train)
    model = search.best_estimator_
    print(f"   best params {search.best_params_}, CV R2 {search.best_score_:.3f}")
    print(f"   test R2 {model.score(X_test, y_test):.3f}")

    print("\n4) Model inspection")
    print(model.summary().head(6).to_string(index=False))
    for name, share in zip(X.columns, model.feature_importances_):
        print(f"   coefficient share  {name:<17} {share:.2%}")
    print(permutation_importance(model, X_test, y_test, random_state=7).to_string(index=False))

    print("\n5) Save and reload")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "melba_sales.json"
        model.save(path)
        restored = MELBA.load(path)
        same = np.array_equal(restored.predict(X_test), model.predict(X_test))
        print(f"   reloaded predictions identical: {same}")

    print("\n6) From fitted model to demand curve")
    typical = X_train.median().to_frame().T
    prices = np.linspace(25.0, 75.0, 21)
    scenarios = typical.loc[typical.index.repeat(len(prices))].reset_index(drop=True)
    scenarios["price"] = prices
    quantities = model.predict(scenarios)
    slope, intercept = np.polyfit(prices, quantities, 1)
    demand = DemandFunction(a=intercept, b=-slope)
    print(f"   linear fit to model predictions: Qd = {demand.a:.1f} - {demand.b:.2f} P")
    for price in (30.0, 50.0, 70.0):
        result = Elasticity.price_demand(demand, price=price)
        print(f"   P={price:.0f}: Q={result.quantity:.1f}, elasticity {result.elasticity:.2f} ({result.category})")


if __name__ == "__main__":
    main()
