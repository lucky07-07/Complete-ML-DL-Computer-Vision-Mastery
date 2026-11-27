# Permutation Importance

> **Time:** about 13 minutes · **Notebook:** [open the notebook](01_permutation_importance.ipynb)

## Meaning

**Permutation importance** asks: how much does the model's score get worse if this feature becomes useless? It makes a feature useless by **shuffling** its column in the test (or validation) data, which breaks its link to the target while keeping realistic values. The drop in score is that feature's importance. Repeat the shuffle a few times and average.

*Analogy:* finding out which player matters most to a team by replacing each one, in turn, with a random person from the crowd and watching how much worse the team plays.

## Why we need it

- Works for any model, from linear regression to deep networks.
- Measured on held-out data, so it reflects what matters for generalisation, not memorisation.
- Easy to explain to non-experts.

## How it works

1. Train the model and compute the baseline score on validation or test data.
2. For each feature: shuffle its column, re-score, record the drop.
3. Repeat a few times with different shuffles; average and report the spread.
4. Rank the features by average drop.

## Architecture

<!-- visual: ml-permutation-importance -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/09_Model_Interpretability/01_Permutation_Importance/) to play, pause, step and change the settings.

**Try this:** watch each column get shuffled in turn. Shuffling *size* wrecks the model (R² drops by more than 1); *distance* matters too (0.47). *noise* scores 0, as it should. Note *rooms*: it is almost a copy of size, so the model barely uses it and shuffling it costs only 0.001, even though rooms is strongly related to price.

## Input → output

| Input | Output |
|---|---|
| A trained model, held-out data and a score | One importance value (score drop) per feature, with a spread |

## Formula

$$
I_j = s - \frac{1}{K}\sum_{k=1}^{K} s_{k,j}
$$

- $s$: score on the original held-out data
- $s_{k,j}$: score after the k-th shuffle of feature j
- $K$: number of repeats

## When to use it

- A first, model-agnostic look at which features a model uses.
- Checking for leakage: a surprisingly important feature is a warning sign.
- Not reliable alone when features are strongly correlated (importance gets shared or hidden).

## Example

On the diabetes dataset (code below), a random forest's built-in impurity importance ranks a column of pure random noise 6th of 11, above age, sex and four blood measurements. Permutation importance on the test set gives that noise column 0.004 ± 0.011, indistinguishable from 0, and puts s5 and bmi far ahead of everything else.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Model-agnostic | Correlated features hide each other's importance |
| Uses held-out data | Shuffling can create unrealistic rows |
| Simple and intuitive | Needs many predictions (slow for big models) |

## Common mistakes

- Computing it on training data, which rewards memorised features.
- Reading low importance as "no relationship with the target".
- Trusting impurity-based tree importances, which favour features with many unique values.

## Python implementation

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

data = load_diabetes()
rng = np.random.default_rng(0)
X = np.c_[data.data, rng.normal(size=len(data.target))]       # add a pure-noise column
names = list(data.feature_names) + ["NOISE"]
X_tr, X_te, y_tr, y_te = train_test_split(X, data.target, test_size=0.3, random_state=0)
rf = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1).fit(X_tr, y_tr)
print("test R2:", round(rf.score(X_te, y_te), 3))

imp = rf.feature_importances_
print("impurity importance (from training):", [(names[i], round(float(imp[i]), 3)) for i in np.argsort(-imp)])

perm = permutation_importance(rf, X_te, y_te, n_repeats=10, random_state=0, n_jobs=-1)
order = np.argsort(-perm.importances_mean)
for i in order:
    print(f"{names[i]:6s} {perm.importances_mean[i]:7.3f} +/- {perm.importances_std[i]:.3f}")
```

Output:

```text
test R2: 0.322
impurity importance (from training): [('bmi', 0.298), ('s5', 0.297), ('bp', 0.092), ('s3', 0.059), ('s6', 0.051), ('NOISE', 0.047), ('age', 0.042), ('s2', 0.042), ('s1', 0.038), ('s4', 0.026), ('sex', 0.008)]
s5       0.195 +/- 0.066
bmi      0.183 +/- 0.020
bp       0.036 +/- 0.012
age      0.006 +/- 0.011
s2       0.005 +/- 0.009
NOISE    0.004 +/- 0.011
sex      0.004 +/- 0.002
s6       0.000 +/- 0.009
s1      -0.001 +/- 0.007
s4      -0.007 +/- 0.008
s3      -0.017 +/- 0.014
```

## Quick questions

### Interview questions

**Q1. Why compute permutation importance on held-out data?**
On training data, a model that memorised a noise feature would appear to rely on it. Held-out data shows which features help on new examples.

**Q2. What happens with two highly correlated features?**
Shuffling one barely hurts because the model can use the other, so both can look unimportant. Group them, or drop one and re-check.

**Q3. Why are impurity-based importances in random forests biased?**
They are computed on training data and favour features with many possible split points (continuous or high-cardinality), even random ones.

### Check yourself

**1.** Permutation importance shuffles...
(a) the rows of the whole table (b) one feature's column at a time (c) the target only (d) the model weights

**2.** A feature with importance close to 0...
(a) has no relationship with the target (b) is not used by the model (or is replaceable by another feature) (c) must be removed (d) causes leakage

**3.** Permutation importance works with...
(a) only linear models (b) only trees (c) any model (d) only neural networks

<details>
<summary><b>Answers</b></summary>

1. **(b) one feature's column at a time.** That breaks only that feature's link to the target.
2. **(b) is not used by the model (or is replaceable by another feature).** Correlated features can hide each other.
3. **(c) any model.** It only needs predictions and a score.

</details>

---

Next: [Partial Dependence and ICE Plots](../02_PDP_and_ICE/README.md)
