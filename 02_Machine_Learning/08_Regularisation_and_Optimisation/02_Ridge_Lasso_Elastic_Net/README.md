# Ridge, Lasso and Elastic Net

> **Time:** about 16 minutes · **Notebook:** [open the notebook](02_ridge_lasso_elastic_net.ipynb)

## Meaning

**Regularisation** adds a penalty to the loss for large weights, so the model prefers simpler explanations:

- **Ridge (L2):** penalty λ·Σw². Shrinks every weight towards 0, never exactly to 0. Great with many correlated features.
- **Lasso (L1):** penalty λ·Σ|w|. Pushes some weights to **exactly 0**, so it also selects features.
- **Elastic net:** a mix of both. Selects features but keeps groups of correlated features together.

The strength λ (called `alpha` in scikit-learn) is a hyperparameter: λ = 0 is ordinary least squares; huge λ forces every weight to 0.

## Why we need it

- Stops overfitting when there are many features or few rows.
- Makes weights stable when features are correlated.
- Lasso gives smaller, more explainable models.

## How it works

1. Standardise the features (the penalty treats every weight the same).
2. Choose ridge, lasso or elastic net.
3. Try a range of λ on a log scale with cross-validation (RidgeCV, LassoCV, ElasticNetCV).
4. Pick the λ with the best validation error (or the simplest model within one standard error of it).

## Architecture

<!-- visual: ml-ridge-lasso -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/08_Regularisation_and_Optimisation/02_Ridge_Lasso_Elastic_Net/) to play, pause, step and change the settings.

**Try this:** scrub λ from small to large. Left: the solution is where the blue error ellipses touch the orange penalty shape. With lasso the diamond's corner lies on an axis, so one weight hits exactly 0. Right: the paths of all 8 weights. With lasso, the 4 noise features (dashed grey) drop to 0 early; switch to *ridge* and every weight only shrinks smoothly, none reaches 0 until λ is huge.

## Input → output

| Input | Output |
|---|---|
| Training data (standardised features) and a penalty strength λ | A linear model with smaller, more stable weights (some exactly 0 for lasso) |

## Formula

$$
\min_w \; \frac{1}{2n}\lVert y - Xw \rVert^2 + \lambda \Big( \alpha \lVert w \rVert_1 + \frac{1-\alpha}{2} \lVert w \rVert_2^2 \Big)
$$

- $\lambda$: penalty strength (alpha in scikit-learn)
- $\alpha$: mix: 1 = lasso, 0 = ridge, in between = elastic net (l1_ratio in scikit-learn)
- $\lVert w \rVert_1, \lVert w \rVert_2^2$: sum of absolute weights; sum of squared weights

## When to use it

- **Ridge:** many useful, correlated features; you want stability, not selection.
- **Lasso:** you believe only a few features matter and want them picked out.
- **Elastic net:** many correlated features and you still want sparsity.

## Example

On data with 100 features of which only 10 matter (code below), plain least squares fits the training data perfectly (R² 1.000) but scores only 0.648 on the test set. Ridge improves the test R² to 0.816. Lasso does far better here (0.977) because only 10 features matter: it keeps just 8 non-zero weights, 7 of them real features. Elastic net with a 50/50 mix keeps 99 weights and scores 0.803.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Simple, fast and very effective against overfitting | Needs scaled features |
| Lasso performs feature selection | λ must be tuned |
| Has a clear geometric and Bayesian meaning | Lasso picks one feature from a correlated group fairly arbitrarily |

## Common mistakes

- Forgetting to standardise, so features with small units are penalised more.
- Penalising the intercept (scikit-learn does not, by default).
- Reading lasso's zero weights as proof that a feature is useless: it may be correlated with a chosen one.

## Python implementation

```python
import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, ElasticNetCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y, true_w = make_regression(n_samples=150, n_features=100, n_informative=10, noise=20, coef=True, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, random_state=0)
alphas = np.logspace(-3, 3, 50)
models = {
    "least squares": LinearRegression(),
    "ridge": RidgeCV(alphas=alphas),
    "lasso": LassoCV(alphas=alphas, max_iter=20000, random_state=0),
    "elastic net": ElasticNetCV(alphas=alphas, l1_ratio=0.5, max_iter=20000, random_state=0),
}
for name, m in models.items():
    pipe = make_pipeline(StandardScaler(), m).fit(X_tr, y_tr)
    coef = pipe[-1].coef_
    print(f"{name:14s} train R2 {pipe.score(X_tr, y_tr):.3f}  test R2 {pipe.score(X_te, y_te):.3f}  non-zero weights {np.sum(np.abs(coef) > 1e-6):3d}")

lasso = make_pipeline(StandardScaler(), LassoCV(alphas=alphas, max_iter=20000, random_state=0)).fit(X_tr, y_tr)
chosen, real = set(np.flatnonzero(lasso[-1].coef_)), set(np.flatnonzero(true_w))
print("lasso alpha:", round(lasso[-1].alpha_, 3), "| real features found:", len(chosen & real), "of", len(real), "| extra features kept:", len(chosen - real))
```

Output:

```text
least squares  train R2 1.000  test R2 0.648  non-zero weights 100
ridge          train R2 0.998  test R2 0.816  non-zero weights 100
lasso          train R2 0.983  test R2 0.977  non-zero weights   8
elastic net    train R2 0.995  test R2 0.803  non-zero weights  99
lasso alpha: 4.715 | real features found: 7 of 10 | extra features kept: 1
```

## Quick questions

### Interview questions

**Q1. Why does lasso give exact zeros but ridge does not?**
The L1 penalty's constraint region is a diamond with corners on the axes, and the loss contours usually first touch it at a corner, where some weights are 0. Ridge's circle has no corners.

**Q2. What happens as λ goes to infinity?**
All weights are forced to 0, and the model predicts the mean of the target (the intercept).

**Q3. When prefer elastic net over lasso?**
When features are strongly correlated: lasso tends to pick one of a group at random, while elastic net keeps the group together and is more stable.

### Check yourself

**1.** Which penalty can set weights to exactly 0?
(a) L2 (ridge) (b) L1 (lasso) (c) neither (d) only dropout

**2.** Increasing λ generally...
(a) increases variance (b) increases bias and lowers variance (c) adds features (d) removes the intercept

**3.** Before ridge or lasso, you should...
(a) one-hot encode the target (b) standardise the features (c) remove the intercept (d) shuffle the labels

<details>
<summary><b>Answers</b></summary>

1. **(b) L1 (lasso).** The diamond's corners.
2. **(b) increases bias and lowers variance.** A simpler, more constrained model.
3. **(b) standardise the features.** So the penalty treats all weights fairly.

</details>

---

Previous: [Gradient Descent: Batch, Stochastic and Mini-batch](../01_Gradient_Descent_Variants/README.md) · Next: [Early Stopping](../03_Early_Stopping/README.md)
