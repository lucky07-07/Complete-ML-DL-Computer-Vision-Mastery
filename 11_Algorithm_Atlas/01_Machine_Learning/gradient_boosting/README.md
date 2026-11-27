# Gradient Boosting

**Builds small trees one after another, each one correcting the errors the previous ones left.**

<!-- visual: gradient-boosting -->

| Type | Input → output | Learns |
|---|---|---|
| Supervised · classification or regression | features → class or number | a sequence of small trees |

## How it works

1. Start with a constant prediction (the average).
2. Compute the leftovers: target minus current prediction (residuals).
3. Fit a small tree to the leftovers and add it, scaled by a learning rate.
4. Repeat; stop when a validation score stops improving.

$$
F_m(x) = F_{m-1}(x) + \eta\, h_m(x), \quad h_m \text{ fitted to } y - F_{m-1}(x)
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Tabular data when you want top accuracy (XGBoost, LightGBM, CatBoost) | You cannot afford tuning (learning rate, depth, rounds) |
| Competitions and production ranking/risk models | Very noisy labels with no validation set to stop early |

## Try it

```python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
model = HistGradientBoostingClassifier(learning_rate=0.1, random_state=0).fit(X_tr, y_tr)
print("test accuracy:", round(model.score(X_te, y_te), 3))
```

```text
test accuracy: 0.986
```

## Watch out

- Smaller learning rate needs more rounds but usually generalises better.
- Unlike a forest, trees depend on each other, so more rounds can overfit.

**Related:** [Random Forest](../random_forest/README.md) · [Decision Tree](../decision_tree/README.md) · [Linear Regression](../linear_regression/README.md)

[All algorithms](../../README.md)
