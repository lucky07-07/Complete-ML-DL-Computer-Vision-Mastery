# Linear Regression

**Predicts a number by fitting the straight line (or flat plane) that is closest to the data.**

<!-- visual: linear-regression -->

| Type | Input → output | Learns |
|---|---|---|
| Supervised · regression | features → a number | one weight per feature + a bias |

## How it works

1. Start with any line (weights 0).
2. Measure the error: mean squared distance from the line to the points.
3. Nudge the weights in the direction that lowers the error (gradient descent), or solve for them directly (least squares).
4. Stop when the error stops falling. Predict with the final line.

$$
\hat{y} = w_1x_1 + \dots + w_nx_n + b \qquad \text{MSE} = \tfrac{1}{n}\textstyle\sum_i (y_i - \hat{y}_i)^2
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| The target is a number and roughly linear in the features | The relationship is strongly curved (add features or use trees) |
| You need a fast, explainable baseline | There are big outliers (they pull the line) |

## Try it

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

X, y = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
model = LinearRegression().fit(X_tr, y_tr)
print("R^2 on test data:", round(model.score(X_te, y_te), 3))
```

```text
R^2 on test data: 0.359
```

## Watch out

- Scale features before gradient descent, or it zig-zags.
- A large learning rate overshoots: try 1.0 in the visual.

**Maths behind it:** [lesson](../../../00_Mathematics/01_Algebra/02_Linear_Equations/README.md)

**Related:** [Logistic Regression](../logistic_regression/README.md) · [Gradient Boosting](../gradient_boosting/README.md)

[All algorithms](../../README.md)
