# Case Study: Predicting Diabetes Progression

> **Time:** about 15 minutes · **Notebook:** [open the notebook](02_diabetes_progression.ipynb)

## Meaning

Doctors want to estimate how much a patient's diabetes will **progress over the next year**, from measurements taken today: age, sex, body-mass index (BMI), blood pressure and six blood tests. The answer is a number, so this is **regression**.

The project follows the standard path:

1. Beat a trivial baseline (always guessing the average).
2. Start with the simplest model and one feature.
3. Add features.
4. Try regularised and non-linear models.
5. Use cross-validation to compare them honestly.
6. Report the error in units a doctor understands.

## Why we need it

- Shows a full regression workflow on real medical data.
- Shows that a simple model can beat a complex one on a small dataset.
- Teaches reporting errors in real units (MAE) next to R².

## How it works

1. Split the data into training and test sets.
2. Compute the baseline: always predict the training average.
3. Fit linear regression on one feature, then on a few, then on all.
4. Compare ridge and gradient boosting with 5-fold cross-validation on the training set.
5. Report test R² and mean absolute error for the final choice.

## Architecture

<!-- visual: ml-app-diabetes -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/12_Real_World_Applications/02_Diabetes_Progression/) to play, pause, step and change the settings.

**Try this:** start with BMI alone: the orange line explains R² = 0.264 of the variation on the test patients, with a mean absolute error of 53.1, against 66.1 for always guessing the average. Add blood pressure and s5 (a blood serum measurement): R² rises to 0.431 and the error falls to 47.3. On the right, each dot is a test patient; dots on the diagonal are perfect predictions, and the pink lines are the errors.

## Input → output

| Input | Output |
|---|---|
| 10 measurements per patient, taken at the start | A predicted disease-progression score one year later (range about 25 to 346) |

## Formula

$$
\hat{y} = w_0 + w_1\,\text{bmi} + w_2\,\text{bp} + w_3\,\text{s5} + \dots, \qquad \text{MAE} = \frac{1}{n}\sum |y_i - \hat{y}_i|
$$

- $\hat{y}$: predicted progression score
- $w$: learned weights
- $\text{MAE}$: mean absolute error, in the same units as the score

## When to use it

- Predicting a quantity (a score, a price, a demand) from a table of features.
- Small datasets: start with linear models, which are hard to beat there.
- Not for diagnosis by itself: the remaining error is large, so it supports a doctor, not replaces one.

## Example

With a 309/133 train/test split (code below), always guessing the average gives a test MAE of 59.5. Linear regression on BMI alone reaches R² 0.231 (MAE 51.3); with BMI, blood pressure and s5, R² 0.363 (MAE 45.8); with all 10 features, R² 0.393 (MAE 44.6). Ridge regression is about the same (test R² 0.397). Gradient boosting is worse here: cross-validated R² 0.453 against 0.521 for ridge, and test R² 0.295. With only 442 patients, the straight-line model wins. Note the gap between cross-validated R² (0.521) and test R² (0.397): with 133 test patients, scores move a lot from one split to another.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Interpretable weights | Remaining error is large (much of the variation is unexplained) |
| Strong baseline on small data | Small data makes every score noisy |
| Errors in real units | Linear models miss interactions unless you add them |

## Common mistakes

- Skipping the baseline, so nobody knows if R² 0.4 is good.
- Choosing the model by the test score instead of cross-validation.
- Assuming the more complex model is better.

## Python implementation

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error

data = load_diabetes(as_frame=True)
X, y = data.data, data.target                  # target: disease progression one year after baseline
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
print(f"{len(X_tr)} training patients, {len(X_te)} test patients; target range {y.min():.0f} to {y.max():.0f}")
print(f"always guess the training average: test MAE {mean_absolute_error(y_te, np.full(len(y_te), y_tr.mean())):.1f}")

for cols in [["bmi"], ["bmi", "bp", "s5"], list(X.columns)]:
    m = LinearRegression().fit(X_tr[cols], y_tr)
    pred = m.predict(X_te[cols])
    name = ", ".join(cols) if len(cols) <= 3 else "all 10 features"
    print(f"linear regression on {name:16s} test R2 {r2_score(y_te, pred):.3f}, MAE {mean_absolute_error(y_te, pred):.1f}")

for name, m in [("ridge (all features)", RidgeCV(alphas=np.logspace(-3, 2, 30))),
                ("gradient boosting", HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0))]:
    cv = cross_val_score(m, X_tr, y_tr, cv=5, scoring="r2")
    m.fit(X_tr, y_tr); pred = m.predict(X_te)
    print(f"{name:22s} 5-fold CV R2 {cv.mean():.3f} +/- {cv.std():.3f}; test R2 {r2_score(y_te, pred):.3f}, MAE {mean_absolute_error(y_te, pred):.1f}")
```

Output:

```text
309 training patients, 133 test patients; target range 25 to 346
always guess the training average: test MAE 59.5
linear regression on bmi              test R2 0.231, MAE 51.3
linear regression on bmi, bp, s5      test R2 0.363, MAE 45.8
linear regression on all 10 features  test R2 0.393, MAE 44.6
ridge (all features)   5-fold CV R2 0.521 +/- 0.049; test R2 0.397, MAE 44.5
gradient boosting      5-fold CV R2 0.453 +/- 0.048; test R2 0.295, MAE 45.5
```

## Quick questions

### Interview questions

**Q1. Why report MAE as well as R²?**
R² is relative and hard to feel; MAE says how far off a typical prediction is in the score's own units, which a doctor can judge.

**Q2. Why can gradient boosting lose to linear regression here?**
With 442 patients and mostly roughly linear effects, the flexible model fits noise; the simple model has less variance.

**Q3. Why do cross-validated and test R² differ?**
Both are estimates from limited data. A single test set of 133 patients is noisy; cross-validation averages over 5 splits.

### Check yourself

**1.** The first model to compare against is...
(a) a deep network (b) always predicting the average (c) gradient boosting (d) k-means

**2.** Adding BMI, blood pressure and s5 instead of BMI alone...
(a) lowered R² (b) raised R² and lowered the error (c) had no effect (d) made the model classify

**3.** To choose between ridge and boosting you should use...
(a) the test set (b) cross-validation on the training set (c) the number of parameters (d) the training score

<details>
<summary><b>Answers</b></summary>

1. **(b) always predicting the average.** A baseline sets the bar.
2. **(b) raised R² and lowered the error.** More informative features help.
3. **(b) cross-validation on the training set.** The test set stays for the final report.

</details>

---

Previous: [Case Study: Breast Cancer Screening](../01_Breast_Cancer_Screening/README.md) · Next: [Case Study: Customer Segmentation](../03_Customer_Segmentation/README.md)
