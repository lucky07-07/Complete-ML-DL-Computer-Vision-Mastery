# Early Stopping

> **Time:** about 12 minutes · **Notebook:** [open the notebook](03_early_stopping.ipynb)

## Meaning

When a flexible model trains for a long time, it first learns the real pattern and then starts memorising the noise in the training data. Training error keeps falling while **validation error** turns up. **Early stopping** watches the validation error during training and stops when it has not improved for a number of checks called the **patience**, then restores the weights from the best check.

*Analogy:* baking bread. You check it every few minutes and take it out when it stops getting better, before it burns.

## Why we need it

- A simple, almost free form of regularisation.
- Saves training time.
- Standard for gradient boosting (XGBoost, LightGBM) and neural networks.

## How it works

1. Hold out a validation set (separate from the test set).
2. After every epoch (or every few boosting rounds), compute the validation loss.
3. Track the best value; if there is no improvement for `patience` checks, stop.
4. Restore the weights (or number of trees) from the best check.

## Architecture

<!-- visual: ml-early-stopping -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/08_Regularisation_and_Optimisation/03_Early_Stopping/) to play, pause, step and change the settings.

**Try this:** a flexible curve (30 bumps) fits 20 noisy points. Early on it learns the wave and both errors fall. Later it wiggles through individual points: training error keeps falling, validation error rises. With patience 5, training stops at epoch 182 and the weights from epoch 74 are restored (green curve). Patience 1 stops almost immediately; patience 12 trains much longer before giving up.

## Input → output

| Input | Output |
|---|---|
| A training run, a validation set and a patience value | The model from the epoch with the lowest validation error |

## Formula

$$
t^* = \arg\min_{t \le T_{\text{stop}}} L_{\text{val}}(w_t), \qquad T_{\text{stop}} = \text{first } t \text{ with no improvement in the last } p \text{ checks}
$$

- $w_t$: the weights after check t
- $L_{\text{val}}$: validation loss
- $p$: patience

## When to use it

- Iterative training: neural networks, gradient boosting, SGD-trained linear models.
- When you do not know how many epochs or trees are enough.
- Combine with other regularisation (weight decay, dropout).

## Example

The code below trains scikit-learn's gradient boosting for up to 1,000 trees on noisy data. With n_iter_no_change=10 it stops after 53 trees instead of 1,000, and its test error is slightly lower (11.38 against 12.00), even though it held back 20% of the training rows for validation. The full model's test curve shows why: its error bottoms out after a few dozen trees and then creeps up as the extra trees fit noise.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Almost free: no extra model or penalty | Needs a validation set |
| Saves time | Noisy validation curves can trigger stops too early |
| Easy to add to any iterative trainer | The patience and check interval are hyperparameters |

## Common mistakes

- Using the test set to decide when to stop.
- Patience too small, so one noisy bump ends training.
- Not restoring the best weights and keeping the last (worse) ones.

## Python implementation

```python
import numpy as np
from sklearn.datasets import make_friedman1
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

X, y = make_friedman1(n_samples=1000, noise=3.0, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

full = GradientBoostingRegressor(n_estimators=1000, learning_rate=0.1, max_depth=4, random_state=0).fit(X_tr, y_tr)
early = GradientBoostingRegressor(n_estimators=1000, learning_rate=0.1, max_depth=4, random_state=0,
                                  validation_fraction=0.2, n_iter_no_change=10).fit(X_tr, y_tr)
print("trees used: full", full.n_estimators_, " early stopping", early.n_estimators_)
print(f"test MSE:   full {mean_squared_error(y_te, full.predict(X_te)):.2f}   early stopping {mean_squared_error(y_te, early.predict(X_te)):.2f}")

test_curve = [mean_squared_error(y_te, p) for p in full.staged_predict(X_te)]
best = int(np.argmin(test_curve)) + 1
print("test MSE after 10, 50, 200, 1000 trees:", [round(test_curve[i - 1], 2) for i in (10, 50, 200, 1000)])
print("(for illustration only) the test curve is lowest at", best, "trees")
```

Output:

```text
trees used: full 1000  early stopping 53
test MSE:   full 12.00   early stopping 11.38
test MSE after 10, 50, 200, 1000 trees: [16.25, 11.45, 11.62, 12.0]
(for illustration only) the test curve is lowest at 50 trees
```

## Quick questions

### Interview questions

**Q1. Why is early stopping a form of regularisation?**
Stopping early limits how far the weights move from their starting values and how much detail the model can fit, much like a penalty on complexity.

**Q2. What is patience, and how do you choose it?**
The number of checks without improvement that are allowed before stopping. Larger patience tolerates noisy validation curves; typical values are 5 to 20 epochs, or 10 to 50 boosting rounds.

**Q3. Why restore the best weights?**
The last weights come from several checks after the best one, when validation error was already rising.

### Check yourself

**1.** Early stopping watches...
(a) training loss (b) validation loss (c) test accuracy (d) the learning rate

**2.** Training loss keeps falling while validation loss rises. This means...
(a) underfitting (b) overfitting (c) a bug in the data (d) perfect training

**3.** XGBoost's early_stopping_rounds is an example of...
(a) patience (b) learning rate (c) regularisation strength λ (d) batch size

<details>
<summary><b>Answers</b></summary>

1. **(b) validation loss.** It is the signal of overfitting.
2. **(b) overfitting.** The model is fitting noise.
3. **(a) patience.** Rounds allowed without improvement.

</details>

---

Previous: [Ridge, Lasso and Elastic Net](../02_Ridge_Lasso_Elastic_Net/README.md)
