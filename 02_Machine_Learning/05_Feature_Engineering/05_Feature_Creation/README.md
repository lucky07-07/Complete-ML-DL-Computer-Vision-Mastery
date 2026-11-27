# Feature Creation

> **Time:** about 13 minutes · **Notebook:** [open the notebook](05_feature_creation.ipynb)

## Meaning

**Feature creation** (feature engineering in the narrow sense) builds new input columns from the existing ones using what you know about the problem:

- **Ratios and differences:** price per square metre, debt-to-income.
- **Polynomials and interactions:** x², x·y.
- **Dates:** day of week, month, "is a holiday", hours since last purchase.
- **Aggregates:** a customer's average spend over the last 30 days.
- **Binning and logs:** turning skewed money amounts into log(amount).

A simple model with the right feature often beats a complex model without it.

## Why we need it

- Models can only use the information they are given, in the form they are given it.
- A linear model cannot draw a circle, but it can if you give it x² + y².
- Domain knowledge is often the biggest source of accuracy gains.

## How it works

1. Ask what would help a human expert decide, and compute that.
2. Add the feature, retrain, and compare the **validation** score.
3. Keep features that help; drop ones that do not.
4. Compute every created feature the same way for training, validation and new data (use a pipeline or function).

## Architecture

<!-- visual: ml-feature-creation -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/05_Feature_Engineering/05_Feature_Creation/) to play, pause, step and change the settings.

**Try this:** with raw x and y, logistic regression can only cut the square with a straight line (about 70% test accuracy). Add the new column r² = x² + y²: in the new view on the right, the classes separate along r², and a straight cut there is a circle in the original picture (about 92%).

## Input → output

| Input | Output |
|---|---|
| Existing columns (numbers, dates, IDs, text) | Extra columns that express useful patterns directly |

## Formula

$$
\phi(x, y) = (x,\; y,\; x^2 + y^2) \;\Rightarrow\; w_0 + w_1 x + w_2 y + w_3 (x^2 + y^2) = 0 \text{ is a circle}
$$

- $\phi$: the feature map: old inputs → new inputs
- $w$: weights of the linear model

## When to use it

- Linear and distance-based models that cannot build interactions on their own.
- Time series and transaction data (lags, rolling averages, time since last event).
- Whenever domain knowledge suggests a meaningful quantity.

## Example

Predicting California house prices, the code below adds bedrooms per room and the logs of population, occupancy and income. A linear model's cross-validated R² rises from 0.604 to 0.662. On XOR-style data, adding the single product feature x·y lifts logistic regression from 53% (chance) to 97%.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Often the largest accuracy gain | Needs domain knowledge and time |
| Makes simple models powerful and explainable | Too many created features can overfit |
| Encodes expert knowledge | Features using future information cause leakage |

## Common mistakes

- Creating a feature from information not available at prediction time (for example, "total purchases this month" when predicting on day 3).
- Computing aggregates over the whole dataset, including test rows.
- Adding hundreds of polynomial features without regularisation.

## Python implementation

```python
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import cross_val_score, KFold

data = fetch_california_housing(as_frame=True)
df, y = data.frame.drop(columns="MedHouseVal"), data.target
cv = KFold(5, shuffle=True, random_state=0)
print(f"raw 8 features:       R2 = {cross_val_score(LinearRegression(), df, y, cv=cv).mean():.3f}")

new = df.copy()
new["bedrooms_per_room"] = df["AveBedrms"] / df["AveRooms"]
new["log_population"] = np.log1p(df["Population"])
new["log_occupancy"] = np.log(df["AveOccup"])
new["log_income"] = np.log(df["MedInc"])
print(f"with 4 created ones: R2 = {cross_val_score(LinearRegression(), new, y, cv=cv).mean():.3f}")

# XOR: the class depends on the product x*y, which a straight line cannot use
rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, size=(600, 2))
cls = (X[:, 0] * X[:, 1] > 0).astype(int)
plain = cross_val_score(LogisticRegression(), X, cls, cv=5).mean()
with_xy = cross_val_score(LogisticRegression(), np.c_[X, X[:, 0] * X[:, 1]], cls, cv=5).mean()
print(f"XOR data: plain {plain:.3f}, with the x*y feature {with_xy:.3f}")
```

Output:

```text
raw 8 features:       R2 = 0.604
with 4 created ones: R2 = 0.662
XOR data: plain 0.527, with the x*y feature 0.970
```

## Quick questions

### Interview questions

**Q1. Why can a created feature beat a bigger model?**
It hands the model the pattern directly. A linear model with the right feature can be as accurate as a complex model and stays simple and explainable.

**Q2. Give two useful features from a timestamp.**
Day of week and hour of day (for weekly and daily patterns), plus flags like weekend or public holiday, and time since the previous event.

**Q3. What is target leakage in feature creation?**
Building a feature from information that would not be known at prediction time, or that is derived from the target itself. It inflates validation scores and fails in production.

### Check yourself

**1.** A logistic regression gets XOR data right after adding...
(a) x + y (b) the product x·y (c) a constant column (d) the row number

**2.** Price per square metre is an example of...
(a) a ratio feature (b) one-hot encoding (c) imputation (d) scaling

**3.** Which feature leaks the future when predicting a loan default at application time?
(a) applicant's income (b) number of missed payments in the next year (c) age (d) loan amount

<details>
<summary><b>Answers</b></summary>

1. **(b) the product x·y.** The class depends exactly on the sign of x·y.
2. **(a) a ratio feature.** It divides one column by another.
3. **(b) number of missed payments in the next year.** It is only known after the outcome happens.

</details>

---

Previous: [Feature Selection](../04_Feature_Selection/README.md)
