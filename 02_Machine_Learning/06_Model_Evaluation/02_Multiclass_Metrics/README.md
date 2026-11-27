# Multi-class Metrics: Macro, Weighted and Micro F1

> **Time:** about 12 minutes · **Notebook:** [open the notebook](02_multiclass_metrics.ipynb)

## Meaning

With more than two classes, the confusion matrix becomes a k × k table: rows are the true class, columns the prediction. We compute precision, recall and F1 **for each class** (that class versus the rest) and then average:

- **Macro** average: plain mean over classes. Every class counts equally, however rare.
- **Weighted** average: weighted by how many examples each class has.
- **Micro** average: pool every decision first. For single-label problems, micro F1 equals accuracy.

## Why we need it

- Accuracy and weighted F1 can look great while a small class is completely ignored.
- Macro F1 reveals poor performance on rare classes.
- Choosing the average is choosing what you care about: every example equally, or every class equally.

## How it works

1. Build the k × k confusion matrix.
2. For each class c: precision = diagonal ÷ column total, recall = diagonal ÷ row total.
3. Compute each class's F1.
4. Average them: macro (equal weights), weighted (by class size), or micro (pooled counts).

## Architecture

<!-- visual: ml-multiclass-f1 -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/06_Model_Evaluation/02_Multiclass_Metrics/) to play, pause, step and change the settings.

**Try this:** lower the rabbit recall to 0. Accuracy only falls from 86% to 84.5% and weighted F1 stays above 0.82, but macro F1 drops to 0.57, because one of three classes is now completely failed. Raise it to 100% and the three averages come together.

## Input → output

| Input | Output |
|---|---|
| True classes and predicted classes for many examples | A k × k confusion matrix, per-class precision/recall/F1, and macro, weighted and micro averages |

## Formula

$$
F_1^{\text{macro}} = \frac{1}{K}\sum_{c=1}^{K} F_{1,c}, \qquad F_1^{\text{weighted}} = \sum_{c=1}^{K} \frac{n_c}{n} F_{1,c}
$$

- $K$: number of classes
- $F_{1,c}$: F1 of class c treated as positive
- $n_c / n$: share of examples that belong to class c

## When to use it

- **Macro F1:** every class matters equally (rare diseases, minority languages).
- **Weighted F1:** you care about the typical example but want precision and recall.
- **Accuracy / micro:** balanced classes, equal costs.

## Example

On the handwritten digits dataset, a deliberately weak classifier that sees only 4 of the 64 pixels reaches 52.9% accuracy (= micro F1) and a macro F1 of 0.508. The per-class table tells the real story: digit 0 has F1 0.92, while digit 2 has only 0.27 and is confused mostly with 1 and 3.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Per-class scores show exactly where the model fails | Several averages can confuse readers |
| Macro F1 protects small classes | Macro F1 is noisy when a class has very few examples |
| Same ideas work for any number of classes | Still depends on the chosen decision rule |

## Common mistakes

- Reporting "F1" without saying which average.
- Reading weighted F1 as if every class were doing well.
- Ignoring the per-class table that classification_report prints.

## Python implementation

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

X, y = load_digits(return_X_y=True)
X = X[:, [20, 28, 36, 44]]                 # a weak model: only 4 of the 64 pixels
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
pred = LogisticRegression(max_iter=2000).fit(X_tr, y_tr).predict(X_te)

print("accuracy   ", round(accuracy_score(y_te, pred), 3))
print("micro F1   ", round(f1_score(y_te, pred, average="micro"), 3))
print("weighted F1", round(f1_score(y_te, pred, average="weighted"), 3))
print("macro F1   ", round(f1_score(y_te, pred, average="macro"), 3))

per = f1_score(y_te, pred, average=None)
print("F1 per digit:", np.round(per, 2))
print("worst digit:", per.argmin(), " best digit:", per.argmax())
print("row of the confusion matrix for the worst digit:", confusion_matrix(y_te, pred)[per.argmin()])
```

Output:

```text
accuracy    0.529
micro F1    0.529
weighted F1 0.508
macro F1    0.508
F1 per digit: [0.92 0.67 0.27 0.47 0.51 0.32 0.62 0.37 0.34 0.6 ]
worst digit: 2  best digit: 0
row of the confusion matrix for the worst digit: [ 1 12 13 18  4  3  2  9  2  7]
```

## Quick questions

### Interview questions

**Q1. When does macro F1 differ a lot from weighted F1?**
When the classes are imbalanced and the model performs differently on small and large classes. A small class done badly hurts macro F1 much more.

**Q2. Why does micro F1 equal accuracy for single-label problems?**
Pooling all classes, every wrong prediction is exactly one false positive (for the predicted class) and one false negative (for the true class), so micro precision = micro recall = accuracy.

**Q3. Which average would you report for a rare-disease classifier?**
Macro F1 (and the per-class recall), because the rare classes are the ones that matter.

### Check yourself

**1.** Macro F1 gives each class...
(a) weight equal to its size (b) equal weight (c) zero weight if rare (d) weight equal to its precision

**2.** In a k × k confusion matrix, the correct predictions are on...
(a) the first row (b) the diagonal (c) the last column (d) the corners

**3.** For single-label classification, micro F1 equals...
(a) macro F1 (b) accuracy (c) recall of the largest class (d) AUC

<details>
<summary><b>Answers</b></summary>

1. **(b) equal weight.** That is why rare classes affect it strongly.
2. **(b) the diagonal.** True class = predicted class.
3. **(b) accuracy.** Pooled precision and recall both equal accuracy.

</details>

---

Previous: [Confusion Matrix, Precision, Recall and F1](../01_Confusion_Matrix_Precision_Recall/README.md) · Next: [ROC and Precision-Recall Curves](../03_ROC_and_PR_Curves/README.md)
