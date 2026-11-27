# Linear Regression

> **Time:** about 16 minutes · **Notebook:** [open the notebook](01_linear_regression.ipynb) · **Helpful background (optional):** [Graphs and coordinates](../../../00_Mathematics/01_Algebra/03_Graphs_and_Coordinates/README.md)

## Meaning

**Linear regression** predicts a number by drawing the straight line that best fits the data: $\hat{y} = wx + b$. "Best" means the line with the smallest total **squared error**, where the error (the **residual**) is the vertical gap between a point and the line.

## Why we need it

- It is the simplest useful model, and the base of many others (logistic regression, neural network layers).
- Its slope is easy to explain: "each extra hour adds 6 marks".
- It trains instantly and gives a strong baseline to beat.

## How it works

1. Start with any line (for example slope 0).
2. For every point, measure the residual: actual minus predicted.
3. Square the residuals and average them: the **mean squared error (MSE)**.
4. Move the slope and intercept to lower the MSE, with gradient descent or with the exact least-squares formula.
5. Predict a new $y$ by reading the line at the new $x$.

## Architecture

<!-- visual: ml-linear-regression -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/02_Supervised_Learning/01_Linear_Regression/) to play, pause, step and change the settings.

**Try this:** press play and watch the line rotate into place while the MSE curve falls. The red segments are the residuals; switch on *show squared errors* to see each one drawn as a square. Drag a point far away: one outlier makes a big square and pulls the whole line. Raise the *learning rate* to see overshooting.

## Input → output

| Input | Output |
|---|---|
| One number x per example (and its known y for training) | A slope w, an intercept b, and a predicted y for any x |

## Formula

$$
\hat{y} = wx + b, \qquad \text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2, \qquad w = \frac{\sum (x_i-\bar x)(y_i-\bar y)}{\sum (x_i-\bar x)^2}
$$

- $w$: slope: change in y when x grows by 1
- $b$: intercept: prediction when x = 0
- $\bar x, \bar y$: averages of x and y
- $y_i - \hat y_i$: the residual of point i

## When to use it

- The relationship looks roughly like a straight line.
- You need a fast, explainable baseline for a number.
- Not for curved patterns (use polynomial features or trees) or for categories (use logistic regression).

## Example

A cab company fits fare = w × distance + b on past rides and finds about ₹14 per km plus a base fare of about ₹46. The app shows that estimate before every ride.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Very fast, exact solution | Only straight-line patterns |
| Easy to explain each coefficient | Sensitive to outliers (squares make big errors huge) |
| Little risk of overfitting with few features | Assumes features add up independently |

## Common mistakes

- Extrapolating far outside the range of the training x values.
- Ignoring outliers that drag the line.
- Reading the slope as cause and effect; it only shows association.

## Python implementation

```python
import numpy as np
rng = np.random.default_rng(0)
km = rng.uniform(1, 20, 50)
fare = 50 + 14 * km + rng.normal(0, 15, 50)

# Least squares by hand
w = ((km - km.mean()) * (fare - fare.mean())).sum() / ((km - km.mean()) ** 2).sum()
b = fare.mean() - w * km.mean()
print(f"by hand:      fare = {w:.2f} * km + {b:.2f}")

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
model = LinearRegression().fit(km.reshape(-1, 1), fare)
print(f"scikit-learn: fare = {model.coef_[0]:.2f} * km + {model.intercept_:.2f}")
pred = model.predict(km.reshape(-1, 1))
print("MSE:", round(mean_squared_error(fare, pred), 1), " R^2:", round(r2_score(fare, pred), 3))
print("predicted fare for 12 km:", round(model.predict([[12]])[0], 1))

# One outlier pulls the line
km2, fare2 = np.append(km, 19), np.append(fare, 40)
m2 = LinearRegression().fit(km2.reshape(-1, 1), fare2)
print(f"with one outlier: slope {m2.coef_[0]:.2f} (was {model.coef_[0]:.2f})")
```

Output:

```text
by hand:      fare = 14.41 * km + 45.95
scikit-learn: fare = 14.41 * km + 45.95
MSE: 223.5  R^2: 0.966
predicted fare for 12 km: 218.9
with one outlier: slope 13.04 (was 14.41)
```

## Quick questions

### Interview questions

**Q1. Why do we square the errors instead of adding them?**
Positive and negative errors would cancel out. Squaring makes every error positive, punishes big errors more, and gives a smooth loss with an exact solution.

**Q2. What does R² mean?**
The share of the variation in y that the model explains. 1 is perfect, 0 is no better than always predicting the average.

**Q3. How do outliers affect linear regression?**
Because errors are squared, a single far-away point can pull the line strongly. Robust losses (such as Huber) or removing bad data help.

### Check yourself

**1.** In ŷ = wx + b, w is...
(a) the intercept (b) the slope (c) the error (d) the prediction

**2.** Linear regression chooses the line that minimises...
(a) the number of points above it (b) the sum of squared vertical errors (c) the slope (d) the largest x

**3.** R² = 0 means the model...
(a) is perfect (b) is no better than predicting the mean (c) is overfitting (d) has no intercept

<details>
<summary><b>Answers</b></summary>

1. **(b) the slope.** w says how much ŷ changes when x grows by 1.
2. **(b) the sum of squared vertical errors.** That is the least-squares criterion.
3. **(b) is no better than predicting the mean.** It explains none of the variation.

</details>

---

Next: [Multiple and Polynomial Regression](../02_Multiple_and_Polynomial_Regression/README.md)
