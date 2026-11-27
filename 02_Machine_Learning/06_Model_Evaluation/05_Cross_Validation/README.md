# Cross-Validation

> **Time:** about 14 minutes · **Notebook:** [open the notebook](05_cross_validation.ipynb)

## Meaning

One train/validation split gives one score, and that score depends on which rows happened to land in validation. **k-fold cross-validation** cuts the data into k equal **folds**, trains k times (each time holding out a different fold), and reports the average and spread of the k scores.

**Stratified** k-fold keeps the class proportions the same in every fold. Other variants: **group** k-fold (keep all rows of one patient together) and **time-series** split (always validate on the future).

## Why we need it

- A more reliable estimate than a single split, especially on small datasets.
- The spread across folds shows how stable the model is.
- It is the standard way to compare models and tune hyperparameters.

## How it works

1. Shuffle (unless the order matters) and split into k folds, stratified by class.
2. For each fold: train on the other k − 1 folds, score on this one.
3. Report mean ± standard deviation of the k scores.
4. Keep a separate final test set that cross-validation never touches.

## Architecture

<!-- visual: ml-cross-validation -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/06_Model_Evaluation/05_Cross_Validation/) to play, pause, step and change the settings.

**Try this:** each round frames a different validation fold. With stratified folds every fold holds 4 or 5 orange rows and the scores are steady (87.6% ± 6.8%). Turn *stratified* off: the file is sorted by class, so the first three folds hold no orange rows at all, and the scores swing wildly (± 22.8%).

## Input → output

| Input | Output |
|---|---|
| A dataset, a model and a number of folds k | k scores, summarised as mean ± standard deviation |

## Formula

$$
\text{CV score} = \frac{1}{k}\sum_{j=1}^{k} \text{score}\big(f_{-j},\; D_j\big)
$$

- $D_j$: fold j, used for validation
- $f_{-j}$: the model trained on all folds except j
- $k$: number of folds, typically 5 or 10

## When to use it

- Small or medium datasets, where one split is too noisy.
- Comparing models or tuning hyperparameters.
- **GroupKFold** when rows from the same person or source must not be split; **TimeSeriesSplit** for time-ordered data.

## Example

The code below scores a decision tree on the breast-cancer data with five different random single splits: the accuracy ranges from 89.5% to 95.6% depending only on the split. 5-fold stratified cross-validation gives 92.6% ± 2.5%. A time-ordered example shows TimeSeriesSplit always training on the past.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Uses every row for both training and validation | k times the training cost |
| Gives a spread, not just a number | Plain k-fold is wrong for grouped or time-ordered data |
| Standard and easy with scikit-learn | Still not a substitute for a final held-out test set |

## Common mistakes

- Preprocessing (scaling, selecting, imputing) before splitting, so folds leak into each other.
- Using plain k-fold on time series: the model sees the future.
- Tuning on cross-validation and then reporting that same score as the final result.

## Python implementation

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, TimeSeriesSplit
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
tree = DecisionTreeClassifier(max_depth=4, random_state=0)
single = []
for seed in range(5):
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=seed)
    single.append(tree.fit(X_tr, y_tr).score(X_va, y_va))
print("five single random splits:", np.round(single, 3))

scores = cross_val_score(tree, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
print("5-fold stratified scores: ", np.round(scores, 3))
print(f"cross-validated accuracy:  {scores.mean():.3f} +/- {scores.std():.3f}")

for i, (tr, va) in enumerate(TimeSeriesSplit(n_splits=4).split(np.arange(20))):
    print(f"time split {i + 1}: train rows {tr.min()}-{tr.max()}, validate rows {va.min()}-{va.max()}")
```

Output:

```text
five single random splits: [0.956 0.947 0.939 0.912 0.895]
5-fold stratified scores:  [0.886 0.956 0.947 0.912 0.929]
cross-validated accuracy:  0.926 +/- 0.025
time split 1: train rows 0-3, validate rows 4-7
time split 2: train rows 0-7, validate rows 8-11
time split 3: train rows 0-11, validate rows 12-15
time split 4: train rows 0-15, validate rows 16-19
```

## Quick questions

### Interview questions

**Q1. Why stratify the folds?**
So every fold has the same class proportions as the whole dataset. Otherwise some folds may have very few or no examples of a rare class, giving noisy or meaningless scores.

**Q2. What is nested cross-validation?**
An outer loop estimates performance, and an inner loop inside each outer training set tunes hyperparameters. It gives an unbiased estimate of a tuned model.

**Q3. Why can't you shuffle time-series data for cross-validation?**
Training on future rows and validating on past ones leaks information that will not exist at prediction time; the score becomes optimistic.

### Check yourself

**1.** In 5-fold CV, each row is used for validation...
(a) 0 times (b) exactly once (c) 5 times (d) randomly

**2.** For data with several rows per patient, use...
(a) KFold (b) GroupKFold (c) LeaveOneOut (d) no CV

**3.** Cross-validation mainly reduces...
(a) training time (b) the variance of the performance estimate (c) the number of features (d) the model size

<details>
<summary><b>Answers</b></summary>

1. **(b) exactly once.** Each fold is held out once.
2. **(b) GroupKFold.** It keeps each patient's rows in one fold.
3. **(b) the variance of the performance estimate.** Averaging k scores gives a steadier estimate.

</details>

---

Previous: [Log Loss (Cross-Entropy)](../04_Log_Loss/README.md) · Next: [Data Leakage](../06_Data_Leakage/README.md)
