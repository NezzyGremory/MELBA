<p align="center">
  <img src="https://raw.githubusercontent.com/NezzyGremory/MELBA/main/assets/readme/hero.svg" alt="MELBA: Mathematical Economics Learning-Based Algorithm. A fitted demand curve draws itself through synthetic sales data." width="100%">
</p>

<p align="center">
  <a href="https://pypi.org/project/melba/"><img src="https://img.shields.io/pypi/v/melba?style=flat-square&labelColor=0a0a0c&color=ff2a36&label=pypi" alt="PyPI version"></a>
  <img src="https://img.shields.io/badge/python-%E2%89%A53.10-ff2a36?style=flat-square&labelColor=0a0a0c" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/deps-numpy%20%C2%B7%20pandas-ff2a36?style=flat-square&labelColor=0a0a0c" alt="Dependencies: NumPy and pandas">
  <a href="https://github.com/NezzyGremory/MELBA/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-ff2a36?style=flat-square&labelColor=0a0a0c" alt="MIT license"></a>
</p>

<p align="center">
  <b>Business regression and economic mathematics in pure NumPy.</b><br>
  Train with GD, SGD, or Adam, stop early, cross-validate, then turn the model into demand curves and elasticities.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-melba-learns">How it learns</a> ·
  <a href="#three-solvers">Solvers</a> ·
  <a href="#from-model-to-economics">Economics</a> ·
  <a href="https://github.com/NezzyGremory/MELBA/blob/main/docs/training.md">Training guide</a> ·
  <a href="https://github.com/NezzyGremory/MELBA/blob/main/CHANGELOG.md">Changelog</a>
</p>

---

**MELBA** (Mathematical Economics Learning-Based Algorithm) pairs a regression engine with an economic mathematics toolkit. You fit a model on business data, then you can feed what it learned straight into demand, revenue, profit, and elasticity calculations. It depends only on NumPy and pandas.

## Installation

~~~bash
pip install melba
~~~

Optional extras: `pip install "melba[plot,test]"` adds Matplotlib for the notebook and pytest for the test suite.

## Quick start

MELBA ships with a synthetic 1,000-row dataset of store-weeks, so you can train a model right away:

~~~python
from melba import MELBA
from melba.datasets import load_business_sales
from melba.model_selection import train_test_split

X, y = load_business_sales(return_X_y=True)   # price, promotion, store size, ... → units_sold
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=7)

model = MELBA(solver="adam", epochs=300, early_stopping=True, random_state=7)
model.fit(X_train, y_train)

print(model.evaluate(X_test, y_test))   # {'mae': 11.5, 'mse': 318.1, 'rmse': 17.8, 'r2': 0.915}
print(model.summary().head())           # terms ranked by standardized coefficient
model.save("melba_sales.json")          # JSON, no pickle
~~~

The dataset is generated, not taken from a real company.

## How MELBA learns

<p align="center">
  <img src="https://raw.githubusercontent.com/NezzyGremory/MELBA/main/assets/readme/huber.svg" alt="Animated plot of squared loss and Huber loss, with the Huber loss, objective, and update formulas appearing line by line." width="100%">
</p>

1. **Feature map:** inputs are standardized. By default MELBA adds squared terms and pairwise products, so it can capture curvature such as diminishing returns to promotion.
2. **Huber loss:** errors inside ±δ are squared and errors outside grow linearly, so a few outlier weeks cannot dominate the fit.
3. **L2 penalty:** λ shrinks the coefficients; the intercept is not penalized.
4. **Safe step size:** for GD and SGD, the step is η/L, where L bounds the gradient's Lipschitz constant. Training stays stable without hand-tuning the learning rate.

This is classical second-degree polynomial Huber regression. MELBA makes no claim of algorithmic novelty or scientific superiority.

## Three solvers

<p align="center">
  <img src="https://raw.githubusercontent.com/NezzyGremory/MELBA/main/assets/readme/solvers.svg" alt="Animated contour plot in which GD, SGD with momentum, and Adam each travel from the same start point to the minimum." width="100%">
</p>

| `solver` | Updates | Use it when |
|---|---|---|
| `"gd"` (default) | Full-batch gradient descent, step η/L | You want deterministic results that match 0.2.0 exactly. |
| `"sgd"` | Shuffled mini-batches with heavy-ball momentum | You want fast epochs on larger tables. |
| `"adam"` | Mini-batch Adam with per-coordinate step sizes | You want a strong default together with early stopping. |

The race above runs the real GD, momentum, and Adam update rules on a small 2-D quadratic.

## Early stopping

<p align="center">
  <img src="https://raw.githubusercontent.com/NezzyGremory/MELBA/main/assets/readme/training.svg" alt="Animated training and validation loss curves from a real MELBA run. The best epoch is marked and training stops ten epochs later." width="100%">
</p>

With `early_stopping=True`, MELBA holds out `validation_fraction` of the training rows. It stops after `n_iter_no_change` epochs without improvement and restores the best weights. The curves above come from a real run on the bundled dataset. `validation_loss_history_`, `best_iteration_`, and `stopped_early_` record what happened.

## Model selection and inspection

~~~python
from melba.inspection import permutation_importance
from melba.model_selection import GridSearchCV, cross_validate

scores = cross_validate(model, X_train, y_train, cv=5, random_state=7)
search = GridSearchCV(model, {"l2_penalty": [0.0, 0.01, 0.1], "huber_delta": [0.5, 1.345]}, cv=3)
search.fit(X_train, y_train)

model.feature_importances_                                  # share of coefficient mass per input
permutation_importance(search.best_estimator_, X_test, y_test)  # score drop when a column is shuffled
~~~

| Module | What it gives you |
|---|---|
| `melba.MELBA` | `fit`, `predict`, `evaluate`, `score`, `get_params`/`set_params`, `summary()`, `save`/`load` |
| `melba.model_selection` | `train_test_split`, `KFold`, `cross_validate`, `GridSearchCV`, `clone` |
| `melba.inspection` | `permutation_importance` |
| `melba.datasets` | `load_business_sales()`, `make_business_sales(n_samples, random_state)` |
| `melba.economics` | demand, supply, cost, revenue, profit, polynomial derivatives, profit optimization, elasticity |

## From model to economics

<p align="center">
  <img src="https://raw.githubusercontent.com/NezzyGremory/MELBA/main/assets/readme/economics.svg" alt="Animated demand curve with a point sliding along it. The revenue rectangle grows and shrinks, and the elasticity label switches between inelastic, unitary, and elastic." width="100%">
</p>

Ask the fitted model how sales respond to price, then hand that response to the economics engine:

~~~python
import numpy as np
from melba.economics import DemandFunction, Elasticity

typical = X_train.median().to_frame().T
prices = np.linspace(25, 75, 21)
scenarios = typical.loc[typical.index.repeat(len(prices))].reset_index(drop=True)
scenarios["price"] = prices

slope, intercept = np.polyfit(prices, model.predict(scenarios), 1)
demand = DemandFunction(a=intercept, b=-slope).
print(Elasticity.price_demand(demand, price=50.0).category)   # 'inelastic'
~~~

The economics engine also works on its own, with parameters you supply:

| Formula | MELBA |
|---|---|
| Demand Qd(P) = a − bP | `DemandFunction(a, b)` |
| Supply Qs(P) = c + dP | `SupplyFunction(c, d)` |
| Total cost TC(Q) = FC + vQ | `CostFunction(fixed_cost, variable_cost)` |
| Revenue TR = P·Q, profit = TR − TC | `RevenueFunction`, `ProfitFunction` |
| Marginal cost, revenue, profit | `marginal_cost`, `marginal_revenue`, `marginal_profit` |
| Bounded profit maximum | `optimize_profit(PolynomialFunction([...]), bounds)` |
| Point elasticity E = (dQ/dP)·(P/Q) | `Elasticity.price_demand(demand, price)` |

Polynomial derivatives are analytical. Profit optimization compares every real stationary point inside the interval with both endpoints, so a zero derivative alone is never treated as proof of a maximum.

## Try it

- **Colab:** [open the walkthrough notebook](https://colab.research.google.com/github/NezzyGremory/MELBA/blob/main/notebooks/MELBA_demo.ipynb). It bundles the source, so nothing needs installing.
- **Full workflow script:** [`examples/train_business_sales.py`](https://github.com/NezzyGremory/MELBA/blob/main/examples/train_business_sales.py). It compares solvers, cross-validates, runs a grid search, inspects the model, saves and reloads it, and computes elasticity.
- **Tests:** `python -m pytest` from a source checkout.

## Limitations

- Inputs must be finite numeric data. MELBA does not encode categories or impute missing values.
- The default quadratic expansion creates O(p²) terms for p input columns.
- Scores describe only the data you evaluate on. Use held-out rows to judge predictive performance.
- No causal estimates, time-series handling, uncertainty intervals, or non-negative prediction constraints. Check predicted quantities before passing them to economic functions.
- Feature importances and elasticities describe the fitted model and the supplied functions, not causal effects.

MELBA is an inspectable learning and calculation tool, not a validated model for making business decisions. More detail: [framework](https://github.com/NezzyGremory/MELBA/blob/main/docs/framework.md) · [algorithm](https://github.com/NezzyGremory/MELBA/blob/main/docs/algorithm.md) · [training](https://github.com/NezzyGremory/MELBA/blob/main/docs/training.md) · [economics](https://github.com/NezzyGremory/MELBA/blob/main/docs/economics.md).

## License

Released under the [MIT License](https://github.com/NezzyGremory/MELBA/blob/main/LICENSE).
Copyright © 2026 **Abdul Muhis**.

You may use, copy, modify, and distribute MELBA, including in commercial work, as long as the copyright notice and license text stay with it. The software comes without warranty.

<p align="center">
  <img src="https://raw.githubusercontent.com/NezzyGremory/MELBA/main/assets/melba-logo.png" alt="MELBA logo" width="96">
</p>
