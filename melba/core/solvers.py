"""Training loop for the regularized Huber objective with several solvers.

Solvers:

- ``"gd"``: full-batch gradient descent, step ``learning_rate / L`` where
  ``L`` bounds the gradient's Lipschitz constant on the whole training set.
- ``"sgd"``: shuffled mini-batch gradient descent with heavy-ball momentum.
  Each step uses the bound computed on its own batch, so a batch holding
  extreme rows takes a proportionally smaller step.
- ``"adam"``: mini-batch Adam with step size ``learning_rate * ADAM_SCALE``.

An epoch is one pass over the training rows. ``loss_history`` records the full
training objective after every epoch, so the three solvers are comparable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .learning import huber_gradient, huber_loss
from .optimization import optimize_huber

SOLVERS = ("gd", "sgd", "adam")
ADAM_SCALE = 0.02
_ADAM_BETA1 = 0.9
_ADAM_BETA2 = 0.999
_ADAM_EPSILON = 1e-8


@dataclass
class TrainingResult:
    """Weights and diagnostics returned by :func:`train_huber`."""

    weights: np.ndarray
    loss_history: list[float]
    converged: bool
    validation_history: list[float] = field(default_factory=list)
    best_iteration: int | None = None
    stopped_early: bool = False


def _augment(design: np.ndarray) -> np.ndarray:
    return np.column_stack((np.ones(design.shape[0]), design))


def _objective(
    weights: np.ndarray,
    augmented: np.ndarray,
    target: np.ndarray,
    l2_penalty: float,
    huber_delta: float,
) -> float:
    residuals = augmented @ weights - target
    data_loss = float(np.mean(huber_loss(residuals, huber_delta)))
    return data_loss + 0.5 * l2_penalty * float(np.sum(weights[1:] ** 2))


def _gradient(
    weights: np.ndarray,
    augmented: np.ndarray,
    target: np.ndarray,
    l2_penalty: float,
    huber_delta: float,
) -> np.ndarray:
    residuals = augmented @ weights - target
    gradient = augmented.T @ huber_gradient(residuals, huber_delta) / target.size
    gradient[1:] += l2_penalty * weights[1:]
    return gradient


def _lipschitz_step(augmented: np.ndarray, learning_rate: float, l2_penalty: float) -> float:
    bound = float(np.sum(augmented * augmented) / augmented.shape[0] + l2_penalty)
    return learning_rate / max(bound, np.finfo(float).eps)


def _validation_loss(
    weights: np.ndarray,
    validation: tuple[np.ndarray, np.ndarray],
    huber_delta: float,
) -> float:
    augmented, target = validation
    residuals = augmented @ weights - target
    return float(np.mean(huber_loss(residuals, huber_delta)))


def train_huber(
    design: np.ndarray,
    target: np.ndarray,
    *,
    solver: str = "gd",
    learning_rate: float,
    epochs: int,
    tolerance: float,
    l2_penalty: float,
    huber_delta: float,
    random_state: int | None,
    batch_size: int = 32,
    momentum: float = 0.9,
    shuffle: bool = True,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
    n_iter_no_change: int = 10,
    verbose: bool = False,
) -> TrainingResult:
    """Fit Huber regression weights; ``design`` excludes the intercept column.

    With ``validation=(design, target)`` the loop tracks the validation Huber
    loss after every epoch, stops after ``n_iter_no_change`` epochs without an
    improvement larger than ``tolerance``, and returns the best weights seen.
    """
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}; got {solver!r}.")

    if solver == "gd" and validation is None and not verbose:
        weights, history, converged = optimize_huber(
            design,
            target,
            learning_rate=learning_rate,
            epochs=epochs,
            tolerance=tolerance,
            l2_penalty=l2_penalty,
            huber_delta=huber_delta,
            random_state=random_state,
        )
        return TrainingResult(weights=weights, loss_history=history, converged=converged)

    sample_count, feature_count = design.shape
    augmented = _augment(design)
    generator = np.random.default_rng(random_state)
    weights = np.zeros(feature_count + 1)
    weights[1:] = generator.normal(0.0, 0.01, size=feature_count)

    validation_set = None
    if validation is not None:
        validation_set = (_augment(validation[0]), validation[1])

    full_step = _lipschitz_step(augmented, learning_rate, l2_penalty)
    batch = min(batch_size, sample_count)
    velocity = np.zeros_like(weights)
    first_moment = np.zeros_like(weights)
    second_moment = np.zeros_like(weights)
    adam_steps = 0
    adam_rate = learning_rate * ADAM_SCALE

    history = [_objective(weights, augmented, target, l2_penalty, huber_delta)]
    validation_history: list[float] = []
    best_weights = weights.copy()
    best_iteration = 0
    best_validation = np.inf
    if validation_set is not None:
        best_validation = _validation_loss(weights, validation_set, huber_delta)
        validation_history.append(best_validation)
    epochs_without_improvement = 0
    converged = False
    stopped_early = False
    report_every = max(1, epochs // 10)

    for epoch in range(1, epochs + 1):
        if solver == "gd":
            gradient = _gradient(weights, augmented, target, l2_penalty, huber_delta)
            weights -= full_step * gradient
        else:
            order = generator.permutation(sample_count) if shuffle else np.arange(sample_count)
            for start in range(0, sample_count, batch):
                rows = order[start : start + batch]
                batch_augmented = augmented[rows]
                gradient = _gradient(
                    weights, batch_augmented, target[rows], l2_penalty, huber_delta
                )
                if solver == "sgd":
                    step = _lipschitz_step(batch_augmented, learning_rate, l2_penalty)
                    velocity = momentum * velocity - step * gradient
                    weights += velocity
                else:
                    adam_steps += 1
                    first_moment = _ADAM_BETA1 * first_moment + (1 - _ADAM_BETA1) * gradient
                    second_moment = (
                        _ADAM_BETA2 * second_moment + (1 - _ADAM_BETA2) * gradient**2
                    )
                    corrected_first = first_moment / (1 - _ADAM_BETA1**adam_steps)
                    corrected_second = second_moment / (1 - _ADAM_BETA2**adam_steps)
                    weights -= adam_rate * corrected_first / (
                        np.sqrt(corrected_second) + _ADAM_EPSILON
                    )

        if not np.isfinite(weights).all():
            raise ArithmeticError(
                "Training diverged to nonfinite weights; lower learning_rate or momentum."
            )

        current_loss = _objective(weights, augmented, target, l2_penalty, huber_delta)
        history.append(current_loss)

        message = f"epoch {epoch}/{epochs}  train_loss={current_loss:.6f}"
        if validation_set is not None:
            validation_loss = _validation_loss(weights, validation_set, huber_delta)
            validation_history.append(validation_loss)
            message += f"  validation_loss={validation_loss:.6f}"
            if validation_loss < best_validation - tolerance:
                best_validation = validation_loss
                best_weights = weights.copy()
                best_iteration = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

        if verbose and (epoch % report_every == 0 or epoch == 1):
            print(message)

        if validation_set is not None and epochs_without_improvement >= n_iter_no_change:
            stopped_early = True
            if verbose:
                print(f"early stopping at epoch {epoch}; best epoch {best_iteration}")
            break
        if abs(history[-2] - current_loss) <= tolerance:
            converged = True
            break

    if validation_set is not None:
        weights = best_weights

    return TrainingResult(
        weights=weights,
        loss_history=history,
        converged=converged,
        validation_history=validation_history,
        best_iteration=best_iteration if validation_set is not None else None,
        stopped_early=stopped_early,
    )
