# MELBA 0.3.0 training, model selection, and inspection

This guide covers the training options added in 0.3.0. The model form and
objective are unchanged; see the [algorithm guide](algorithm.md).

## Solvers

All solvers minimize the same convex objective: mean Huber loss on the
standardized target plus `(λ/2)·||w||²` on the non-intercept coefficients.

| `solver` | Update | Step size |
|---|---|---|
| `"gd"` (default) | full-batch gradient descent | `learning_rate / B`, with `B = ||A||_F² / n + λ` over all training rows |
| `"sgd"` | mini-batch gradient descent with heavy-ball momentum | `learning_rate / B_batch`, the same bound computed on each batch |
| `"adam"` | mini-batch Adam (β₁ = 0.9, β₂ = 0.999, ε = 1e-8) | `learning_rate × 0.02` |

`batch_size` (default 32) and `shuffle` (default `True`) apply to `sgd` and
`adam`. `momentum` (default 0.9, in `[0, 1)`) applies to `sgd`. Because each
mini-batch step is scaled by that batch's own bound, a batch containing
extreme rows takes a proportionally smaller step; with `learning_rate <= 1`
the heavy-ball iteration stays inside its stability region.

One epoch is one pass over the training rows. `loss_history_` records the
full training objective before training and after every epoch, so curves from
different solvers are comparable. The default `solver="gd"` without early
stopping reproduces 0.2.0 results exactly.

## Early stopping

With `early_stopping=True`, MELBA holds out `validation_fraction` (default
0.1) of the training rows, chosen with `random_state`. Feature scaling and
target normalization are fitted on the remaining rows only. After every epoch
it computes the validation Huber loss (without the penalty). Training stops
after `n_iter_no_change` (default 10) epochs without an improvement larger
than `tolerance`, and the weights from the best validation epoch are kept.

Fitted attributes:

- `validation_loss_history_`: validation loss before training and after each epoch.
- `best_iteration_`: the epoch whose weights were kept.
- `stopped_early_`: whether the patience limit ended training.

`verbose=True` prints progress about ten times per fit.

## Interpretation

- `term_names_`: names of the model terms, such as `price`, `price^2`, and `price*promotion_budget`.
- `coef_`, `intercept_`: coefficients in standardized units, aligned with `term_names_`.
- `summary()`: a DataFrame of terms and coefficients, sorted by magnitude.
- `feature_importances_`: each input's share of the absolute coefficient mass. A squared term counts fully toward its feature; an interaction is split equally.
- `melba.inspection.permutation_importance(model, X, y)`: the drop in score when each column is shuffled. Use held-out rows.

When the model is fitted on a DataFrame with string column names, they are
stored in `feature_names_in_`, and later DataFrames passed to `predict` must
have the same columns in the same order.

These measures describe the fitted model. They are not causal effects.

## Model selection

`melba.model_selection` provides:

- `train_test_split(X, y, test_size=0.2, random_state=None)`: keeps DataFrame and Series types.
- `KFold(n_splits=5, shuffle=True, random_state=None)`.
- `cross_validate(estimator, X, y, cv=5)`: per-fold `test_mae`, `test_mse`, `test_rmse`, `test_r2`, `train_r2`, and `fit_time`.
- `GridSearchCV(estimator, param_grid, cv=5, scoring="r2")`: exhaustive search; `scoring` may also be `"mae"`, `"mse"`, or `"rmse"` (lower is better).
- `clone(estimator)`: an unfitted copy with the same parameters.

`MELBA` provides `get_params`, `set_params` (which clears the fitted state),
and `score` (R-squared), so it works with these helpers.

## Saving models

`model.save(path)` writes a JSON file with the parameters and fitted arrays;
`MELBA.load(path)` restores it and reproduces predictions exactly. JSON is
used instead of pickle, so loading a model file never executes code.

## Synthetic dataset

`melba.datasets.load_business_sales()` returns a bundled 1,000-row table of
store-weeks with `price`, `competitor_price`, `promotion_budget`,
`store_size`, `customer_rating`, `holiday_season`, and the target
`units_sold`. `make_business_sales(n_samples, random_state)` generates tables
of any size. The bundled file equals `make_business_sales(1000, 42)`.

The target is built from a linear demand curve in price, a competitor-price
effect, diminishing returns to promotion (a squared term), a price-promotion
interaction, Gaussian noise, and about 2% outlier weeks. These are the shapes
MELBA's quadratic terms and Huber loss are designed for. The values are
generated and are not observations from any company.
