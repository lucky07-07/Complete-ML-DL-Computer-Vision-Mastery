# Training, Validation and Test Sets

> **Time:** about 14 minutes · **Notebook:** [open the notebook](04_train_validation_test.ipynb)

## Meaning

We split the data into three parts. The **training set** is what the model learns from. The **validation set** is used to choose between models and settings. The **test set** is locked away and used **once**, at the very end, to report how well the final model works on new data.

*Analogy:* homework problems (training), mock exams to decide how to study (validation), and the real exam (test).

## Why we need it

- A model always looks good on the data it learned from; we need unseen data to measure it.
- Choosing settings with the test set makes the test score too optimistic.
- A clean split is the only way to trust a reported number.

## How it works

1. **Shuffle** the rows so each part looks like the whole dataset.
2. Cut it, for example 60% train, 20% validation, 20% test.
3. Train each candidate model on the training set.
4. Pick the candidate with the best **validation** score.
5. Score the chosen model **once** on the test set and report that number.

## Architecture

<!-- visual: ml-data-split -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/01_Fundamentals/04_Train_Validation_Test/) to play, pause, step and change the settings.

**Try this:** move the *validation share* slider to 0. Now the model is chosen by training error, which always prefers the wiggliest curve, and the test error at the end gets worse. With a validation set the choice is sensible.

## Input → output

| Input | Output |
|---|---|
| One dataset | Three disjoint parts: train, validation, test |

## Formula

$$
D = D_{\text{train}} \cup D_{\text{val}} \cup D_{\text{test}}, \qquad \text{pick } m^* = \arg\min_m \text{Err}_{\text{val}}(m), \ \text{report } \text{Err}_{\text{test}}(m^*)
$$

- $D$: the full dataset
- $m$: one candidate model or setting
- $\text{Err}$: the error measured on that part

## When to use it

- Always, before you train anything.
- With little data, replace the single validation set with cross-validation (see Model Evaluation).
- With time-ordered data, split by time: train on the past, test on the future.

## Example

A bank has 10,000 past loans. It trains on 6,000, tries ten models and keeps the one with the best validation score on 2,000, and quotes the score on the final 2,000 loans in its report.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Simple and fast | Uses data that could have been used for training |
| Gives an honest estimate of real-world performance | With small data, the scores vary a lot by split |

## Common mistakes

- Looking at the test score many times and tweaking the model after each look.
- Scaling or cleaning the data using statistics from all rows before splitting (leakage).
- Random splits for time series, which let the model peek at the future.

## Python implementation

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

rng = np.random.default_rng(1)
x = rng.uniform(-1, 1, 120).reshape(-1, 1)
y = np.sin(3 * x).ravel() + rng.normal(0, 0.3, 120)

# 60 / 20 / 20 split: first take the test set away, then split the rest
x_rest, x_test, y_rest, y_test = train_test_split(x, y, test_size=0.2, random_state=0)
x_tr, x_val, y_tr, y_val = train_test_split(x_rest, y_rest, test_size=0.25, random_state=0)
print("train", len(x_tr), " validation", len(x_val), " test", len(x_test))

# Choose the polynomial degree with the validation set
scores = {}
for d in [1, 2, 3, 5, 9, 15]:
    m = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(x_tr, y_tr)
    print(f"degree {d:2d}  train MSE {mean_squared_error(y_tr, m.predict(x_tr)):.3f}"
          f"  validation MSE {mean_squared_error(y_val, m.predict(x_val)):.3f}")

    scores[d] = mean_squared_error(y_val, m.predict(x_val))

best = min(scores, key=scores.get)
print("chosen degree:", best)
final = make_pipeline(PolynomialFeatures(best), LinearRegression()).fit(x_rest, y_rest)
print("test MSE, measured once:", round(mean_squared_error(y_test, final.predict(x_test)), 3))
```

Output:

```text
train 72  validation 24  test 24
degree  1  train MSE 0.253  validation MSE 0.201
degree  2  train MSE 0.251  validation MSE 0.219
degree  3  train MSE 0.096  validation MSE 0.036
degree  5  train MSE 0.096  validation MSE 0.036
degree  9  train MSE 0.093  validation MSE 0.041
degree 15  train MSE 0.080  validation MSE 0.170
chosen degree: 5
test MSE, measured once: 0.087
```

## Quick questions

### Interview questions

**Q1. Why do we need a validation set if we already have a test set?**
Choosing models uses up the data you choose with. If you choose with the test set, its score is no longer an unbiased estimate. The validation set absorbs the choosing, so the test set stays fresh.

**Q2. How would you split time-series data?**
By time: train on earlier periods, validate on a later period, test on the latest. Random shuffling would let the model learn from the future.

**Q3. What is a typical split, and when would you change it?**
Around 60/20/20 or 70/15/15. With millions of rows a 1% test set is plenty; with very little data use cross-validation instead.

### Check yourself

**1.** Which set is used to choose hyperparameters?
(a) training (b) validation (c) test (d) none

**2.** How many times should you look at the test score while developing?
(a) after every change (b) once, at the end (c) never (d) ten times

**3.** Why shuffle before a random split?
(a) to make training faster (b) so each part looks like the whole dataset (c) to remove labels (d) to add noise

<details>
<summary><b>Answers</b></summary>

1. **(b) validation.** Validation guides choices; test is kept for the final report.
2. **(b) once, at the end.** Each look leaks a little information into your choices.
3. **(b) so each part looks like the whole dataset.** Sorted data would put different kinds of rows into different parts.

</details>

---

Previous: [Features and Labels](../03_Features_and_Labels/README.md) · Next: [Underfitting, Overfitting and the Bias-Variance Trade-off](../05_Overfitting_and_Bias_Variance/README.md)
