# Grid Search and Random Search

> **Time:** about 14 minutes · **Notebook:** [open the notebook](01_grid_and_random_search.ipynb)

## Meaning

**Hyperparameters** are settings you choose before training: k in k-NN, the depth of a tree, the strength of regularisation. **Parameters** (weights, split thresholds) are learned from data; hyperparameters are not.

- **Grid search** tries every combination from lists of values (for example 3 depths × 3 learning rates = 9 runs).
- **Random search** samples a fixed number of combinations at random from ranges or distributions.

Each candidate is scored by cross-validation, and the best one is refitted on all training data.

## Why we need it

- Default settings are rarely the best for your data.
- A systematic search is reproducible and avoids tuning by gut feeling.
- Random search finds good settings with far fewer trials when only a few hyperparameters really matter, which is usually the case.

## How it works

1. Choose the hyperparameters and a range for each (use log scales for things like learning rate and regularisation).
2. Grid: list values for each and try all combinations. Random: draw n combinations.
3. Score each combination with k-fold cross-validation on the training set.
4. Refit the best combination on all training data; report its score on the untouched test set.

## Architecture

<!-- visual: ml-grid-random -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/07_Hyperparameter_Tuning/01_Grid_and_Random_Search/) to play, pause, step and change the settings.

**Try this:** the colour shows the real validation error of a kernel ridge model for every (λ, width) pair: the width matters a lot, λ hardly at all. With 9 trials the grid tries only 3 different widths (ticks on the right edge); random search tries 9. Raise the budget to 25: the grid still tries only 5 widths.

## Input → output

| Input | Output |
|---|---|
| A model, a search space of hyperparameters, a budget and a scoring rule | The best hyperparameter setting, its cross-validated score, and a refitted model |

## Formula

$$
\lambda^* = \arg\min_{\lambda \in \Lambda} \; \frac{1}{k}\sum_{j=1}^{k} \text{Loss}\big(f_{\lambda, -j},\; D_j\big)
$$

- $\lambda$: one hyperparameter setting
- $\Lambda$: the set of settings tried (the grid or the random samples)
- $f_{\lambda,-j}$: the model trained with \lambda on all folds except j

## When to use it

- **Grid:** 1 or 2 hyperparameters with a few sensible values each.
- **Random:** 3 or more hyperparameters, or continuous ranges.
- For expensive models, prefer Bayesian optimisation or successive halving (next lessons).

## Example

Tuning an SVM on the digits dataset (code below): a 4 × 4 grid over C and gamma (16 settings) reaches 97.85% cross-validated accuracy; a random search with the same budget of 16 draws from log-uniform ranges reaches 97.93%, at a C and gamma the grid never tried. Checked once on the test set, the winners score 98.3% and 98.7%.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Simple and easy to parallelise | Grid cost grows exponentially with the number of hyperparameters |
| Random search scales to many hyperparameters | Neither method learns from earlier trials |
| Works with any model and metric | Many trials on small data can overfit the validation folds |

## Common mistakes

- Using a linear grid for parameters that vary over orders of magnitude (use 0.001, 0.01, 0.1, 1 …).
- Tuning on the test set, or reporting the best CV score as the final result.
- Leaving preprocessing outside the searched pipeline (leakage).

## Python implementation

```python
import numpy as np
from scipy.stats import loguniform
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
pipe = make_pipeline(StandardScaler(), SVC())

grid = GridSearchCV(pipe, {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [1e-4, 1e-3, 1e-2, 1e-1]}, cv=3).fit(X_tr, y_tr)
print("grid search:   best CV accuracy", round(grid.best_score_, 4), grid.best_params_)

rand = RandomizedSearchCV(pipe, {"svc__C": loguniform(0.1, 100), "svc__gamma": loguniform(1e-4, 1e-1)},
                          n_iter=16, cv=3, random_state=0).fit(X_tr, y_tr)
best = {k: round(float(v), 5) for k, v in rand.best_params_.items()}
print("random search: best CV accuracy", round(rand.best_score_, 4), best)

print("test accuracy, grid winner:  ", round(grid.score(X_te, y_te), 4))
print("test accuracy, random winner:", round(rand.score(X_te, y_te), 4))
```

Output:

```text
grid search:   best CV accuracy 0.9785 {'svc__C': 10, 'svc__gamma': 0.01}
random search: best CV accuracy 0.9793 {'svc__C': 6.43117, 'svc__gamma': 0.00431}
test accuracy, grid winner:   0.9833
test accuracy, random winner: 0.987
```

## Quick questions

### Interview questions

**Q1. What is the difference between a parameter and a hyperparameter?**
Parameters (weights, split thresholds) are learned from the training data; hyperparameters (depth, learning rate, k) are chosen before training and control how learning happens.

**Q2. Why does random search often beat grid search with the same budget?**
Usually only a few hyperparameters matter. A grid repeats the same few values of the important one, while random search tries a new value of every hyperparameter in each trial.

**Q3. Why refit on all training data after the search?**
Cross-validation models were trained on only part of the data. Refitting the best setting on all training rows gives a slightly better final model.

### Check yourself

**1.** A grid of 5 depths × 4 learning rates × 3 subsamples has how many settings?
(a) 12 (b) 60 (c) 20 (d) 5

**2.** Which scale is best for searching a learning rate?
(a) linear 0.1, 0.2, 0.3 (b) logarithmic 0.001, 0.01, 0.1 (c) only 0 and 1 (d) integers

**3.** The final, reported performance should come from...
(a) the best CV score (b) the training score (c) a test set never used in the search (d) the grid size

<details>
<summary><b>Answers</b></summary>

1. **(b) 60.** 5 × 4 × 3 = 60.
2. **(b) logarithmic 0.001, 0.01, 0.1.** Its effect changes by orders of magnitude.
3. **(c) a test set never used in the search.** The search has already overfitted to its CV score a little.

</details>

---

Next: [Bayesian Optimisation](../02_Bayesian_Optimisation/README.md)
