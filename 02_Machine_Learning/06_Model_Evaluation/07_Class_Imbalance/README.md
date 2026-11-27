# Class Imbalance

> **Time:** about 14 minutes · **Notebook:** [open the notebook](07_class_imbalance.ipynb)

## Meaning

A dataset is **imbalanced** when one class is much rarer than the other: 1 fraud in 1,000 payments, 2% positive tests. A model that always predicts the common class gets very high accuracy and is useless. Ordinary training also tends to sacrifice the rare class because it contributes little to the total loss.

Common fixes:

- **Better metrics:** recall, precision, F1, PR-AUC instead of accuracy.
- **Class weights:** make mistakes on the rare class cost more.
- **Threshold moving:** lower the decision threshold for the rare class.
- **Resampling:** oversample the rare class (or SMOTE), or undersample the common one, on training data only.

## Why we need it

- Most important real problems are imbalanced: fraud, disease, defects, churn.
- Without care, the model reports 99% accuracy and catches almost nothing.
- The right fix depends on the cost of misses versus false alarms.

## How it works

1. Measure the imbalance and pick a suitable metric (recall at a precision floor, F1, PR-AUC).
2. Use stratified splits so every fold has rare examples.
3. Try class_weight="balanced" or threshold tuning on the validation set first: cheap and effective.
4. Try resampling inside the training folds only.

## Architecture

<!-- visual: ml-imbalance -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/06_Model_Evaluation/07_Class_Imbalance/) to play, pause, step and change the settings.

**Try this:** with 5% orange points, always saying "blue" already scores 95.2%. The plain model gets 96.3% accuracy but catches only 37.5% of orange points. Switch to *class weights*: recall jumps to 86% and accuracy drops to 88%. *Threshold 0.2* sits in between. Accuracy hides all of this.

## Input → output

| Input | Output |
|---|---|
| A training set where one class is rare | A model (and threshold) tuned to catch the rare class at an acceptable false-alarm rate |

## Formula

$$
w_c = \frac{n}{K \, n_c}, \qquad \text{loss} = -\frac{1}{n}\sum_{i} w_{y_i} \log p_{i, y_i}
$$

- $w_c$: weight for class c (scikit-learn's "balanced" rule)
- $n_c$: number of training rows in class c
- $K$: number of classes

## When to use it

- Any time the rare class is the one you care about.
- **Class weights / threshold:** first choice, no data copying.
- **Resampling:** when the model has no class_weight option, or as an experiment.

## Example

In the code below (3.5% positives), always predicting "negative" already scores 96.5% accuracy. A plain logistic regression scores 96.7% but catches only 9% of the positives. class_weight="balanced" catches 68% at the cost of many false alarms (precision 10%), and moving the threshold to 0.15 lands in between (precision 37%, recall 35%) with the best F1. Which one is right depends on what a miss and a false alarm cost.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Simple fixes (weights, thresholds) work well | Every fix trades precision for recall |
| Proper metrics make the trade-off visible | Oversampling can overfit to copied rows |
| Resampling works with any model | Undersampling throws data away |

## Common mistakes

- Judging the model by accuracy.
- Resampling before the train/test split (leakage).
- Balancing the test set: it must reflect the real-world class ratio.

## Python implementation

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

X, y = make_classification(n_samples=10000, n_features=8, n_informative=3, weights=[0.97], class_sep=0.7, random_state=3)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
print("positives in training data:", y_tr.sum(), "of", len(y_tr))

def report(name, pred):
    print(f"{name:22s} acc {accuracy_score(y_te, pred):.3f}  precision {precision_score(y_te, pred, zero_division=0):.3f}  "
          f"recall {recall_score(y_te, pred):.3f}  F1 {f1_score(y_te, pred):.3f}")

report("always negative", np.zeros_like(y_te))
plain = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
report("plain", plain.predict(X_te))

weighted = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_tr, y_tr)
report("class_weight=balanced", weighted.predict(X_te))
report("plain, threshold 0.15", (plain.predict_proba(X_te)[:, 1] >= 0.15).astype(int))
```

Output:

```text
positives in training data: 214 of 6000
always negative        acc 0.965  precision 0.000  recall 0.000  F1 0.000
plain                  acc 0.967  precision 0.867  recall 0.092  F1 0.166
class_weight=balanced  acc 0.763  precision 0.097  recall 0.683  F1 0.170
plain, threshold 0.15  acc 0.956  precision 0.374  recall 0.345  F1 0.359
```

## Quick questions

### Interview questions

**Q1. Why is accuracy misleading on imbalanced data?**
The majority class dominates the count. A model that never predicts the rare class can still score very high accuracy while being useless for the task.

**Q2. Class weights or oversampling?**
Class weights change the loss directly without copying data and are usually tried first. Oversampling works for models without weight support but can overfit to repeated examples.

**Q3. Should you balance the test set?**
No. The test set should reflect the real class ratio so the metrics describe real-world performance.

### Check yourself

**1.** 1% of transactions are fraud. Predicting "not fraud" always gives accuracy...
(a) 1% (b) 50% (c) 99% (d) 0%

**2.** class_weight="balanced" mainly increases...
(a) precision (b) recall on the rare class (c) training data size (d) the number of features

**3.** Resampling must be applied to...
(a) the whole dataset (b) the test set (c) training data only (inside folds) (d) the labels only

<details>
<summary><b>Answers</b></summary>

1. **(c) 99%.** It is right on every non-fraud case.
2. **(b) recall on the rare class.** Rare-class mistakes cost more, so the model flags more of them.
3. **(c) training data only (inside folds).** Otherwise copies leak into validation.

</details>

---

Previous: [Data Leakage](../06_Data_Leakage/README.md)
