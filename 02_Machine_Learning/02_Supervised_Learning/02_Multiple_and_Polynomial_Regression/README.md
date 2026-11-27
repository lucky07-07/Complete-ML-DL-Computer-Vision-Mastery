# Multiple and Polynomial Regression

> **Time:** about 15 minutes · **Notebook:** [open the notebook](02_multiple_and_polynomial_regression.ipynb)

## Meaning

**Multiple linear regression** uses several features at once: $\hat y = w_1x_1 + w_2x_2 + \dots + b$. Each weight says how much the prediction changes when that one feature grows by 1 and the others stay fixed.

**Polynomial regression** fits curves with the same machinery: it adds new features $x^2, x^3, \dots$ and then fits an ordinary linear model on them. The model is still "linear" in its weights, even though the curve bends.

## Why we need it

- Real outcomes depend on many factors at once.
- Many patterns are curved (speed vs fuel use, age vs income).
- Shows a key trick: change the features, keep the simple model.

## How it works

1. Put all features in a table $X$ (one column per feature).
2. For curves, add columns $x^2, x^3, \dots, x^d$; $d$ is the **degree**.
3. Solve least squares for one weight per column.
4. Pick the degree with validation data: too low underfits, too high overfits.

## Architecture

<!-- visual: ml-poly-regression -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/02_Supervised_Learning/02_Multiple_and_Polynomial_Regression/) to play, pause, step and change the settings.

**Try this:** change the *degree*. The boxes show each power-of-x feature with its learned weight as a bar. Degree 1 is a straight line; degree 3 follows the bend; degree 9 starts to wiggle and the test R² drops while the train R² keeps rising.

## Input → output

| Input | Output |
|---|---|
| Several features per example (or one x expanded into powers) | One weight per feature, and a predicted number |

## Formula

$$
\hat y = b + \sum_{j=1}^{d} w_j x_j, \qquad \text{polynomial: } \hat y = b + w_1 x + w_2 x^2 + \dots + w_d x^d, \qquad \mathbf{w} = (X^\top X)^{-1}X^\top y
$$

- $x_j$: feature j
- $w_j$: weight of feature j
- $d$: number of features, or the polynomial degree
- $X$: the feature table with a column of ones for b

## When to use it

- Several numeric features that each push the outcome up or down.
- A smooth curve with one or two bends (use a low degree, 2 or 3).
- Avoid high degrees: they explode outside the data range.

## Example

Predicting a diabetes disease score from ten health measurements at once (BMI, blood pressure, blood tests) explains about a third of the variation on test data, more than twice as much as BMI alone.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Uses many features together | High degrees overfit and blow up at the edges |
| Polynomials model curves with no new algorithm | Correlated features make weights unstable |
| Still fast and exact | Feature scales affect how weights look |

## Common mistakes

- Comparing raw weights of features with different units (scale first).
- Using degree 10 because training R² is higher.
- Forgetting that $x$ and $x^2$ are strongly correlated; scale the features.

## Python implementation

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)

one = LinearRegression().fit(X_tr[["bmi"]], y_tr)
allf = LinearRegression().fit(X_tr, y_tr)
print("test R^2, BMI only:    ", round(r2_score(y_te, one.predict(X_te[["bmi"]])), 3))
print("test R^2, all features:", round(r2_score(y_te, allf.predict(X_te)), 3))
print("weights:", dict(zip(X.columns, allf.coef_.round(0).tolist())))

# Polynomial regression = linear regression on x, x^2, x^3 ...
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
rng = np.random.default_rng(4)
x = rng.uniform(-1, 1, 60).reshape(-1, 1)
yc = 2 * x.ravel() ** 3 - x.ravel() + rng.normal(0, 0.15, 60)
x_tr, x_te, yc_tr, yc_te = train_test_split(x, yc, test_size=0.5, random_state=0)
for d in [1, 2, 3, 6, 12]:
    m = make_pipeline(PolynomialFeatures(d, include_bias=False), StandardScaler(), LinearRegression()).fit(x_tr, yc_tr)
    print(f"degree {d:2d}  train R^2 {r2_score(yc_tr, m.predict(x_tr)):.3f}  test R^2 {r2_score(yc_te, m.predict(x_te)):.3f}")
```

Output:

```text
test R^2, BMI only:     0.158
test R^2, all features: 0.359
weights: {'age': -43.0, 'sex': -209.0, 'bmi': 593.0, 'bp': 303.0, 's1': -560.0, 's2': 261.0, 's3': -9.0, 's4': 136.0, 's5': 703.0, 's6': 28.0}
degree  1  train R^2 0.059  test R^2 0.061
degree  2  train R^2 0.075  test R^2 0.182
degree  3  train R^2 0.855  test R^2 0.754
degree  6  train R^2 0.887  test R^2 0.737
degree 12  train R^2 0.898  test R^2 0.716
```

## Quick questions

### Interview questions

**Q1. Why is polynomial regression still called a linear model?**
The prediction is a weighted sum of features; only the features ($x^2, x^3$) are non-linear in x. The weights enter linearly, so the same least-squares solution works.

**Q2. What is multicollinearity and why does it matter?**
Two or more features are strongly correlated. The model cannot tell their effects apart, so weights become unstable and hard to interpret, though predictions may still be fine.

**Q3. How do you choose the polynomial degree?**
Try several degrees and keep the one with the best validation or cross-validation score.

### Check yourself

**1.** A degree-3 polynomial in one variable uses the features...
(a) x only (b) x, x², x³ (c) x³ only (d) e^x

**2.** High-degree polynomials usually...
(a) underfit (b) overfit and swing wildly at the edges (c) have no weights (d) cannot be trained

**3.** In multiple regression, the weight of a feature tells you...
(a) its correlation with every other feature (b) the change in ŷ when that feature grows by 1, others fixed (c) the R² (d) the number of rows

<details>
<summary><b>Answers</b></summary>

1. **(b) x, x², x³.** It adds powers of x up to 3.
2. **(b) overfit and swing wildly at the edges.** They follow noise and explode outside the data.
3. **(b) the change in ŷ when that feature grows by 1, others fixed.** Each weight is a partial effect.

</details>

---

Previous: [Linear Regression](../01_Linear_Regression/README.md) · Next: [Logistic Regression](../03_Logistic_Regression/README.md)
