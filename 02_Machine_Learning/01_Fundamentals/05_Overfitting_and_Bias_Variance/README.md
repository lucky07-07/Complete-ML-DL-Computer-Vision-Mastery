# Underfitting, Overfitting and the Bias-Variance Trade-off

> **Time:** about 16 minutes · **Notebook:** [open the notebook](05_overfitting_and_bias_variance.ipynb)

## Meaning

**Underfitting** means the model is too simple to capture the pattern: it does badly even on training data. **Overfitting** means the model is so flexible that it memorises the noise in the training data: it does great on training data and badly on new data.

**Bias** is error from wrong assumptions (too simple). **Variance** is error from being too sensitive to the exact training sample (too complex). Making a model more flexible lowers bias but raises variance; the best model balances the two.

## Why we need it

- It explains why a model with 100% training accuracy can still be useless.
- It tells you what to do next: more complexity, or more data and regularisation.
- Almost every tuning decision is a bias-variance decision.

## How it works

1. Train models of increasing complexity (for example, polynomial degree 1 to 12).
2. Measure the error on training data and on held-out data for each one.
3. Training error keeps falling as complexity grows.
4. Held-out error falls, then rises again: the bottom of that U is the sweet spot.

## Architecture

<!-- visual: ml-bias-variance -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/01_Fundamentals/05_Overfitting_and_Bias_Variance/) to play, pause, step and change the settings.

**Try this:** set *model complexity* to 1: all six fitted curves agree with each other but miss the shape (high bias). Set it to 12: the curves are wild and disagree (high variance). The right panel shows the training error falling while the test error makes a U.

## Input → output

| Input | Output |
|---|---|
| Models of different complexity | Training and test error for each, and the best complexity |

## Formula

$$
\mathbb{E}\big[(y - \hat{f}(x))^2\big] = \text{Bias}[\hat f(x)]^2 + \text{Var}[\hat f(x)] + \sigma^2
$$

- $\hat f$: the model trained on one random training set
- $\text{Bias}$: how far the average model is from the truth
- $\text{Var}$: how much the model changes between training sets
- $\sigma^2$: noise in the labels that no model can remove

## When to use it

- High training error: underfitting. Use a richer model or better features.
- Low training error but high validation error: overfitting. Get more data, regularise, or simplify.

## Example

A student who memorises last year's answers (overfitting) fails when the questions change. A student who only learned "the answer is usually C" (underfitting) fails both. A student who learned the method does well on both.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Gives a clear diagnosis from two numbers | The clean U-shape can blur with very large models and data |
| Guides what to try next | The decomposition is exact only for squared error |

## Common mistakes

- Celebrating a high training score.
- Adding complexity to fix overfitting (it makes it worse).
- Fixing underfitting by collecting more data alone; a too-simple model stays too simple.

## Python implementation

```python
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

rng = np.random.default_rng(7)
f = lambda x: np.sin(4.5 * x)
x_tr = rng.uniform(-1, 1, 20).reshape(-1, 1); y_tr = f(x_tr).ravel() + rng.normal(0, 0.3, 20)
x_te = rng.uniform(-1, 1, 500).reshape(-1, 1); y_te = f(x_te).ravel() + rng.normal(0, 0.3, 500)

for d in [1, 2, 3, 5, 8, 12]:
    m = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(x_tr, y_tr)
    tr = mean_squared_error(y_tr, m.predict(x_tr)); te = mean_squared_error(y_te, m.predict(x_te))
    print(f"degree {d:2d}  train {tr:6.3f}  test {te:8.3f}")

# Refit degree 1 and degree 12 on 50 fresh training sets and look at the predictions at x = 0.35
for d in [1, 12]:
    preds = []
    for s in range(50):
        r = np.random.default_rng(100 + s)
        xs = r.uniform(-1, 1, 20).reshape(-1, 1); ys = f(xs).ravel() + r.normal(0, 0.3, 20)
        preds.append(make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(xs, ys).predict([[0.35]])[0])
    preds = np.array(preds)
    print(f"degree {d:2d}: bias^2 {(preds.mean() - f(0.35)) ** 2:.3f}   variance {preds.var():.3f}")
```

Output:

```text
degree  1  train  0.409  test    0.690
degree  2  train  0.376  test    0.730
degree  3  train  0.079  test    0.333
degree  5  train  0.042  test    0.131
degree  8  train  0.031  test    0.151
degree 12  train  0.023  test 5707.437
degree  1: bias^2 0.930   variance 0.029
degree 12: bias^2 0.004   variance 0.121
```

## Quick questions

### Interview questions

**Q1. How do you recognise overfitting from numbers?**
Training error is low but validation or test error is much higher. The gap between them is the warning sign.

**Q2. Name three ways to reduce overfitting.**
Get more training data, add regularisation (such as ridge or dropout), use a simpler model, or stop training early.

**Q3. Explain bias and variance in one sentence each.**
Bias is error because the model's assumptions are too simple. Variance is error because the model changes a lot when the training data changes.

### Check yourself

**1.** Training error 2%, test error 30%. This is...
(a) underfitting (b) overfitting (c) a perfect model (d) data with no noise

**2.** Increasing model complexity usually...
(a) raises bias and lowers variance (b) lowers bias and raises variance (c) lowers both (d) raises both

**3.** Which error can no model remove?
(a) bias (b) variance (c) label noise (d) training error

<details>
<summary><b>Answers</b></summary>

1. **(b) overfitting.** A big gap between training and test error is overfitting.
2. **(b) lowers bias and raises variance.** More flexible models fit better but become more sensitive.
3. **(c) label noise.** Noise in the labels is random; the best possible model still pays it.

</details>

---

Previous: [Training, Validation and Test Sets](../04_Train_Validation_Test/README.md) · Next: [The Machine Learning Workflow](../06_The_ML_Workflow/README.md)
