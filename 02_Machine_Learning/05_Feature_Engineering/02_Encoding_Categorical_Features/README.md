# Encoding Categorical Features

> **Time:** about 13 minutes · **Notebook:** [open the notebook](02_encoding_categorical_features.ipynb)

## Meaning

A **categorical** feature takes values from a fixed set of names: city, colour, payment method. Models need numbers, so we **encode** the categories.

- **Label (ordinal) encoding:** each category gets an integer code. Only correct when the categories really have an order (small < medium < large).
- **One-hot encoding:** one new 0/1 column per category.
- **Target encoding:** replace each category with the average target value for that category, computed on training data and smoothed towards the overall average.

## Why we need it

- Almost every real dataset has text categories.
- A wrong encoding silently makes a model worse: label codes suggest Delhi (3) is "more" than Bhopal (1).
- With thousands of categories (product IDs, postcodes), one-hot explodes and target encoding keeps it to one column.

## How it works

1. Check whether the categories have a real order. If yes, use ordinal codes in that order.
2. If not, and there are few categories, use one-hot (drop one column for linear models to avoid redundancy).
3. For many categories, use target encoding with smoothing, computed inside cross-validation folds to avoid leakage.
4. Decide what happens to a category never seen in training (for example, `handle_unknown="ignore"`).

## Architecture

<!-- visual: ml-encoding -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/05_Feature_Engineering/02_Encoding_Categorical_Features/) to play, pause, step and change the settings.

**Try this:** switch the encoding. With label codes, the linear model has to draw one straight line through the cities in alphabetical order (red dashed line) and its error is about 3 times higher. One-hot and target encoding both let it learn each city's own rent.

## Input → output

| Input | Output |
|---|---|
| A column of category names, such as cities | One or more numeric columns: a code, a set of 0/1 columns, or an average target value |

## Formula

$$
\text{TE}(c) = \frac{n_c \, \bar{y}_c + m \, \bar{y}}{n_c + m}
$$

- $n_c$: number of training rows with category c
- $\bar{y}_c$: average target for category c
- $\bar{y}$: overall average target
- $m$: smoothing strength: how many rows of the overall average to mix in

## When to use it

- **Ordinal codes:** ordered categories (education level, T-shirt size), and for tree models generally.
- **One-hot:** unordered categories with up to a few dozen values, especially for linear models and neural networks.
- **Target encoding:** high-cardinality columns (hundreds or thousands of values).

## Example

Predicting rent from city: a linear model with label codes has a test error (RMSE) of about 7.4 thousand rupees; with one-hot it drops to about 2.6. In the code below (600 rentals), the cross-validated R² of a linear model is 0.10 with ordinal codes and 0.90 with one-hot or target encoding.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| One-hot makes no assumptions about order | One-hot creates many sparse columns |
| Target encoding stays compact with many categories | Target encoding can leak the target if not done inside folds |
| Ordinal codes are tiny and work well for trees | Ordinal codes invent an order that may not exist |

## Common mistakes

- Label-encoding unordered categories for a linear model or k-NN.
- Computing target encoding on the full data, including the rows being predicted.
- Not handling categories that appear only in the test data.

## Python implementation

```python
import numpy as np
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, KFold
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
cities = np.array(["Agra", "Bhopal", "Chennai", "Delhi", "Indore", "Pune"])
rent = {"Agra": 12, "Bhopal": 9, "Chennai": 22, "Delhi": 28, "Indore": 10, "Pune": 20}
city = rng.choice(cities, size=600)
y = np.array([rent[c] for c in city]) + rng.normal(0, 2.5, size=600)
X = city.reshape(-1, 1)

print("one-hot columns for 'Delhi':", OneHotEncoder().fit(X).transform([["Delhi"]]).toarray()[0])
print("ordinal code for 'Delhi':   ", OrdinalEncoder().fit(X).transform([["Delhi"]])[0])

for name, enc in [("ordinal codes", OrdinalEncoder()), ("one-hot", OneHotEncoder(handle_unknown="ignore")), ("target encoding", TargetEncoder(cv=KFold(5, shuffle=True, random_state=0)))]:
    r2 = cross_val_score(make_pipeline(enc, LinearRegression()), X, y, cv=5, scoring="r2").mean()
    print(f"{name:16s}: cross-validated R2 = {r2:.3f}")

te = TargetEncoder(cv=KFold(5, shuffle=True, random_state=0)).fit(X, y)
print("learned target encoding per city:")
for c, v in zip(te.categories_[0], te.encodings_[0]):
    print(f"  {c:8s} {v:6.2f}   (true average {rent[c]})")
```

Output:

```text
one-hot columns for 'Delhi': [0. 0. 0. 1. 0. 0.]
ordinal code for 'Delhi':    [3.]
ordinal codes   : cross-validated R2 = 0.096
one-hot         : cross-validated R2 = 0.897
target encoding : cross-validated R2 = 0.897
learned target encoding per city:
  Agra      11.92   (true average 12)
  Bhopal     8.44   (true average 9)
  Chennai   21.71   (true average 22)
  Delhi     28.50   (true average 28)
  Indore    10.20   (true average 10)
  Pune      19.86   (true average 20)
```

## Quick questions

### Interview questions

**Q1. Why is label encoding risky for a linear model?**
The model treats the codes as numbers and assumes the effect grows evenly from code 0 to code 5. For unordered categories that order is meaningless.

**Q2. What is the dummy-variable trap?**
With an intercept, the one-hot columns of one feature always add up to 1, so one column is redundant. Dropping one column (drop="first") removes the perfect collinearity.

**Q3. How do you stop target encoding from leaking?**
Compute each row's encoding from other rows only: inside cross-validation folds (scikit-learn's TargetEncoder does this with cross-fitting) and with smoothing towards the global mean.

### Check yourself

**1.** Colour has the values red, green and blue (no order). For logistic regression, use...
(a) label encoding (b) one-hot encoding (c) drop the column (d) min-max scaling

**2.** A postcode column has 20,000 values. A compact choice is...
(a) one-hot encoding (b) target encoding (c) label encoding for a linear model (d) dropping all rows

**3.** Smoothing in target encoding mainly helps...
(a) frequent categories (b) rare categories (c) numeric features (d) the test set size

<details>
<summary><b>Answers</b></summary>

1. **(b) one-hot encoding.** One-hot treats each colour as its own yes/no feature.
2. **(b) target encoding.** It turns the column into a single numeric column.
3. **(b) rare categories.** A rare category's average is noisy, so it is pulled towards the overall average.

</details>

---

Previous: [Feature Scaling](../01_Feature_Scaling/README.md) · Next: [Handling Missing Values](../03_Missing_Values/README.md)
