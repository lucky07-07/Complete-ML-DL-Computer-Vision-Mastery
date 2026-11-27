# Handling Missing Values

> **Time:** about 13 minutes · **Notebook:** [open the notebook](03_missing_values.ipynb)

## Meaning

Real data has **missing values**: a sensor fails, a customer skips a question. Most models cannot accept blanks, so we either drop rows or columns, or **impute** (fill in) the missing values.

- **Mean or median imputation:** fill with the column's average or middle value.
- **Most-frequent:** for categories.
- **k-NN imputation:** copy the average from the most similar complete rows.
- **Model-based (iterative) imputation:** predict the missing feature from the other features.

Often it also helps to add a **missing indicator**: a 0/1 column saying "this value was blank".

## Why we need it

- Dropping every row with a blank can throw away most of the data.
- Being missing can itself be informative (an empty "income" field may mean something).
- Some imputations distort the data, which hurts the model and any statistics you report.

## How it works

1. Find out *why* values are missing: at random, or for a reason related to the data.
2. Start with a simple imputer (median for numbers, most-frequent for categories) plus missing indicators.
3. Try k-NN or iterative imputation when features are strongly related.
4. Fit the imputer on the training data only, inside a pipeline.
5. Tree boosters like HistGradientBoosting and XGBoost can handle blanks natively.

## Architecture

<!-- visual: ml-imputation -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/05_Feature_Engineering/03_Missing_Values/) to play, pause, step and change the settings.

**Try this:** with *mean* imputation every missing value lands on the same horizontal line, the spread of feature 2 shrinks and its correlation with feature 1 drops from 0.95 to 0.80. Switch to *regression*: the error falls from about 0.23 to about 0.08 and the correlation is kept. Raise the missing share to 50% and compare again.

## Input → output

| Input | Output |
|---|---|
| A table with some blank cells | The same table with every blank filled (optionally plus 0/1 missing-indicator columns) |

## Formula

$$
\hat{x}_{ij} = \begin{cases} x_{ij} & \text{if observed} \\ \text{mean}_j \text{ or } \text{median}_j \text{ or } f_j(x_{i,-j}) & \text{if missing} \end{cases}
$$

- $x_{ij}$: value of feature j for row i
- $f_j(x_{i,-j})$: a model that predicts feature j from the row's other features

## When to use it

- **Median:** quick, robust default for numbers.
- **k-NN or iterative:** when features are correlated and you have enough rows.
- **Drop the column:** when most of it is missing and it is not important.
- **Native handling:** gradient-boosted trees learn which way to send blanks.

## Example

On the diabetes dataset with 30% of the blood-pressure, BMI and blood-sugar values removed at random, the code below compares imputers inside a pipeline. With no blanks the model scores R² 0.480. Iterative imputation gets closest (0.458); mean and k-NN imputation give about 0.43 to 0.44. Dropping incomplete rows keeps only 158 of 442 patients: the score (0.448) looks fine, but it is measured on a much smaller, possibly different group of people.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Keeps all rows | Mean imputation shrinks variance and weakens correlations |
| Simple imputers are fast and robust | Model-based imputation is slower and can overfit |
| Model-based imputers keep relationships between features | Every imputation invents values, so uncertainty is understated |

## Common mistakes

- Imputing before splitting, so the test rows influence the fill values.
- Dropping all incomplete rows without checking how many are lost.
- Forgetting that "missing" may carry information: add an indicator column.

## Python implementation

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

X, y = load_diabetes(return_X_y=True)
rng = np.random.default_rng(0)
X_miss = X.copy()
for j in [2, 3, 8]:                       # bmi, blood pressure, blood sugar (s5)
    X_miss[rng.random(len(X)) < 0.3, j] = np.nan
print("rows with at least one blank:", np.isnan(X_miss).any(axis=1).sum(), "of", len(X))

print(f"no blanks at all (reference): R2 = {cross_val_score(Ridge(alpha=0.1), X, y, cv=5).mean():.3f}")
keep = ~np.isnan(X_miss).any(axis=1)
print(f"drop incomplete rows ({keep.sum()} left): R2 = {cross_val_score(Ridge(alpha=0.1), X_miss[keep], y[keep], cv=5).mean():.3f}")
for name, imp in [("mean", SimpleImputer(strategy="mean")), ("median + indicator", SimpleImputer(strategy="median", add_indicator=True)),
                  ("k-NN (k=5)", KNNImputer(n_neighbors=5)), ("iterative", IterativeImputer(random_state=0))]:
    r2 = cross_val_score(make_pipeline(imp, Ridge(alpha=0.1)), X_miss, y, cv=5).mean()
    print(f"{name:20s}: R2 = {r2:.3f}")
```

Output:

```text
rows with at least one blank: 284 of 442
no blanks at all (reference): R2 = 0.480
drop incomplete rows (158 left): R2 = 0.448
mean                : R2 = 0.434
median + indicator  : R2 = 0.423
k-NN (k=5)          : R2 = 0.439
iterative           : R2 = 0.458
```

## Quick questions

### Interview questions

**Q1. Why add a missing-indicator column?**
If the fact that a value is missing is related to the target, the indicator lets the model use that signal, even after the blank has been filled.

**Q2. Mean or median imputation?**
The median is not pulled by outliers or skewed distributions, so it is usually the safer default for numeric features.

**Q3. What does mean imputation do to the data?**
It puts all missing values at one point, which reduces the feature's variance and weakens its correlation with other features.

### Check yourself

**1.** The safest place to fit an imputer is...
(a) on the whole dataset (b) on the training data, inside a pipeline (c) on the test set (d) after the model is trained

**2.** Which imputer uses other features to guess a missing value?
(a) mean (b) most frequent (c) iterative (model-based) (d) constant

**3.** Mean imputation tends to...
(a) increase variance (b) reduce variance (c) add outliers (d) remove rows

<details>
<summary><b>Answers</b></summary>

1. **(b) on the training data, inside a pipeline.** That keeps test data unseen.
2. **(c) iterative (model-based).** It predicts each feature from the others.
3. **(b) reduce variance.** Every filled value sits exactly at the mean.

</details>

---

Previous: [Encoding Categorical Features](../02_Encoding_Categorical_Features/README.md) · Next: [Feature Selection](../04_Feature_Selection/README.md)
