# Bagging, Random Forest and Extra Trees

> **Time:** about 16 minutes · **Notebook:** [open the notebook](01_bagging_and_random_forest.ipynb) · **Helpful background (optional):** [Decision Trees](../../02_Supervised_Learning/07_Decision_Trees/README.md)

## Meaning

An **ensemble** combines many models into one. **Bagging** (bootstrap aggregating) trains many copies of a model, each on a random **bootstrap sample** of the data (rows drawn with replacement), and averages their answers. A **random forest** is bagging with decision trees plus one extra trick: at each split, a tree may only consider a random subset of the features. **Extra Trees** go further and also pick the split thresholds at random.

*Analogy:* ask 100 people to guess the number of sweets in a jar. Individual guesses are noisy, but the average is usually very close.

## Why we need it

- Single deep trees overfit; averaging many different trees cancels out much of that noise (lower variance).
- Random forests work well with almost no tuning, on almost any table of data.
- The rows each tree did not see (out-of-bag rows) give a free validation score.

## How it works

1. Draw a bootstrap sample: n rows picked at random **with replacement** from the n training rows.
2. Grow a deep tree on it; at each split, look only at a random subset of features (often √d of the d features).
3. Repeat for hundreds of trees, each on its own sample.
4. Predict: majority vote of the trees (classification) or their average (regression).

## Architecture

<!-- visual: ml-random-forest -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/03_Ensemble_Learning/01_Bagging_and_Random_Forest/) to play, pause, step and change the settings.

**Try this:** watch each small map: every tree sees a different sample (doubled dots were drawn twice) and draws a different, blocky boundary. In the *Vote* phase the big map shows the combined vote: smoother, and more accurate on test data than the average single tree. Hover the big map to see which trees vote for which colour. Set *number of trees* to 1 to see a lone tree again.

## Input → output

| Input | Output |
|---|---|
| A table of features and labels | Many trees; a prediction by majority vote or average, with a vote share |

## Formula

$$
\hat y(x) = \text{majority}\{T_1(x), \dots, T_B(x)\} \quad\text{or}\quad \hat y(x) = \frac{1}{B}\sum_{b=1}^{B} T_b(x)
$$

- $T_b$: tree number b, trained on bootstrap sample b
- $B$: number of trees (n_estimators)

## When to use it

- A first strong model for tabular data, before trying boosting.
- Noisy data where a single tree overfits.
- When you want a quick, built-in estimate of feature importance and an out-of-bag score.

## Example

On the breast cancer dataset, a random forest of 300 trees reaches higher test accuracy than a single unpruned tree, without any tuning.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Strong accuracy with little tuning | Slower and larger than one tree |
| Hard to overfit by adding more trees | Less interpretable than one tree |
| Out-of-bag score and feature importances for free | Cannot extrapolate beyond the training range in regression |

## Common mistakes

- Expecting more trees to fix bias: if each tree is too shallow, the forest is too simple too.
- Trusting impurity-based feature importance blindly; it favours features with many unique values. Use permutation importance.
- Forgetting `random_state`, then being surprised by different results each run.

## Python implementation

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, ExtraTreesClassifier

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

models = {
    "one deep tree": DecisionTreeClassifier(random_state=0),
    "bagging (300 trees)": BaggingClassifier(DecisionTreeClassifier(), n_estimators=300, random_state=0),
    "random forest (300)": RandomForestClassifier(n_estimators=300, random_state=0),
    "extra trees (300)": ExtraTreesClassifier(n_estimators=300, random_state=0),
}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    print(f"{name:22} test accuracy {m.score(X_te, y_te):.3f}")

# Out-of-bag score: each tree is checked on the rows it never saw
rf = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=0).fit(X_tr, y_tr)
print("out-of-bag accuracy:", round(rf.oob_score_, 3))

# A bootstrap sample contains about 63% of the distinct rows
import numpy as np
rng = np.random.default_rng(0)
idx = rng.integers(0, len(X_tr), len(X_tr))
print("distinct rows in one bootstrap sample:", round(len(np.unique(idx)) / len(X_tr), 3))
```

Output:

```text
one deep tree          test accuracy 0.906
bagging (300 trees)    test accuracy 0.930
random forest (300)    test accuracy 0.953
extra trees (300)      test accuracy 0.942
out-of-bag accuracy: 0.967
distinct rows in one bootstrap sample: 0.628
```

## Quick questions

### Interview questions

**Q1. Why does a random forest pick a random subset of features at each split?**
To make the trees different from each other. If one feature is very strong, every bagged tree would split on it first and the trees would be nearly identical; averaging identical trees does not reduce variance.

**Q2. What is the out-of-bag (OOB) score?**
Each tree is trained on a bootstrap sample that leaves out about 37% of the rows. Predicting each row using only the trees that did not see it gives a free validation estimate.

**Q3. Does bagging reduce bias or variance?**
Mainly variance. It averages many high-variance models (deep trees). It does not make a too-simple model more expressive.

### Check yourself

**1.** A bootstrap sample is drawn...
(a) without replacement (b) with replacement (c) from the test set (d) only from one class

**2.** Extra Trees differ from a random forest because they...
(a) use no bootstrap and random thresholds (b) use linear models (c) need scaled features (d) use boosting

**3.** Adding more trees to a random forest usually...
(a) causes heavy overfitting (b) stabilises the result and rarely hurts accuracy (c) reduces training time (d) removes the need for data

<details>
<summary><b>Answers</b></summary>

1. **(b) with replacement.** Some rows appear twice, some not at all.
2. **(a) use no bootstrap and random thresholds.** By default Extra Trees use the whole sample and random split thresholds.
3. **(b) stabilises the result and rarely hurts accuracy.** More trees average more noise away; the cost is time.

</details>

---

Next: [AdaBoost](../02_AdaBoost/README.md)
