# Changelog

## 0.3.1

- Package author is now listed as Abdul Muhis.
- New README with animated figures. No code changes.

## 0.3.0

### Added

- Mini-batch solvers: `solver="sgd"` (heavy-ball momentum) and `solver="adam"`, with `batch_size`, `momentum`, and `shuffle`.
- Early stopping on a held-out validation split: `early_stopping`, `validation_fraction`, `n_iter_no_change`; the best weights are kept. New attributes `validation_loss_history_`, `best_iteration_`, `stopped_early_`.
- `verbose` training progress.
- Estimator API: `score`, `get_params`, `set_params`, and a readable `repr`.
- Interpretation: `feature_names_in_`, `term_names_`, `coef_`, `intercept_`, `feature_importances_`, and `summary()`.
- `save` / `MELBA.load` with a JSON model format.
- `melba.model_selection`: `train_test_split`, `KFold`, `cross_validate`, `GridSearchCV`, `clone`.
- `melba.inspection.permutation_importance`.
- `melba.datasets`: bundled 1,000-row synthetic `business_sales` table, `load_business_sales`, and `make_business_sales`.
- Example `examples/train_business_sales.py` and the [training guide](docs/training.md).

### Unchanged

- The default `solver="gd"` without early stopping gives the same results as 0.2.0.

## 0.2.0

- Economic mathematics toolkit: linear demand, supply, cost, revenue, and profit functions; polynomial derivatives; bounded profit optimization; price elasticity.

## 0.1.0

- Initial regression engine: quadratic feature map, Huber loss, L2 penalty, full-batch gradient descent, and evaluation metrics.
