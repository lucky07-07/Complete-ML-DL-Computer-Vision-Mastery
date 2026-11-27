# Confusion Matrix, Precision, Recall and F1

> **Time:** about 15 minutes · **Notebook:** [open the notebook](01_confusion_matrix_precision_recall.ipynb)

## Meaning

For a yes/no classifier, every prediction falls into one of four boxes, the **confusion matrix**:

- **TP** (true positive): really yes, predicted yes.
- **FN** (false negative): really yes, predicted no (a miss).
- **FP** (false positive): really no, predicted yes (a false alarm).
- **TN** (true negative): really no, predicted no.

From these we get **precision** (of everything flagged, how much was right), **recall** (of everything real, how much we caught) and **F1** (one number that balances both).

*Analogy:* a fishing net. Recall: how many of the fish in the lake you caught. Precision: how much of what is in your net is fish rather than old boots.

## Why we need it

- Accuracy hides which mistakes a model makes, and some mistakes cost far more than others.
- A missed cancer (FN) and a false alarm (FP) have very different consequences.
- Precision and recall let you tune the decision threshold for the real cost of each mistake.

## How it works

1. The model outputs a score or probability for each example.
2. Choose a **threshold**: score ≥ threshold means "predict positive".
3. Count TP, FN, FP and TN against the true labels.
4. Compute precision = TP ÷ (TP + FP), recall = TP ÷ (TP + FN), F1 = 2PR ÷ (P + R).
5. Move the threshold to trade precision against recall.

## Architecture

<!-- visual: ml-confusion -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/06_Model_Evaluation/01_Confusion_Matrix_Precision_Recall/) to play, pause, step and change the settings.

**Try this:** drag the threshold. Lower it to 0.2: recall climbs towards 100% but precision falls, because healthy people get flagged too. Raise it to 0.8: precision rises and recall drops. Then lower *share of positives*: accuracy stays high while precision suffers, because there are so few sick people to find.

## Input → output

| Input | Output |
|---|---|
| True labels and the model's scores (plus a threshold) | A 2 × 2 table of counts, and precision, recall, F1, accuracy |

## Formula

$$
\text{precision} = \frac{TP}{TP + FP}, \quad \text{recall} = \frac{TP}{TP + FN}, \quad F_1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}
$$

- $TP, FP, FN, TN$: true positives, false positives, false negatives, true negatives
- $F_1$: harmonic mean of precision and recall: high only when both are high

## When to use it

- **Recall** first when misses are costly: disease screening, fraud, safety faults.
- **Precision** first when false alarms are costly: spam filters, recommending a risky treatment.
- **F1** when you need one number and both matter, especially with imbalanced classes.

## Example

On the breast-cancer dataset (malignant = positive), the logistic regression below catches 60 of 64 malignant tumours at the default 0.5 threshold (recall 93.8%) with 4 false alarms (precision 93.8%). Lowering the threshold to 0.1 catches 63 of 64 (recall 98.4%), but precision falls to 81.8%. Raising it to 0.8 gives no false alarms at all (precision 100%) and misses 7 tumours.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Shows exactly which mistakes happen | Depends on the threshold you pick |
| Precision and recall map to real costs | F1 ignores true negatives |
| Works for any threshold | Precision depends on how common the positive class is |

## Common mistakes

- Reporting accuracy alone on imbalanced data.
- Mixing up which class is "positive" (scikit-learn uses label 1 by default).
- Choosing the threshold on the test set instead of the validation set.

## Python implementation

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, classification_report

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y                                  # make malignant = 1 (the positive class)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
p = model.predict_proba(X_te)[:, 1]

pred = (p >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
print(f"threshold 0.5:  TP {tp}  FN {fn}  FP {fp}  TN {tn}")
print(classification_report(y_te, pred, target_names=["benign", "malignant"], digits=3))

for t in [0.1, 0.2, 0.5, 0.8, 0.95]:
    pred = (p >= t).astype(int)
    print(f"threshold {t:4.2f}: precision {precision_score(y_te, pred):.3f}  recall {recall_score(y_te, pred):.3f}  F1 {f1_score(y_te, pred):.3f}")
```

Output:

```text
threshold 0.5:  TP 60  FN 4  FP 4  TN 103
              precision    recall  f1-score   support

      benign      0.963     0.963     0.963       107
   malignant      0.938     0.938     0.938        64

    accuracy                          0.953       171
   macro avg      0.950     0.950     0.950       171
weighted avg      0.953     0.953     0.953       171

threshold 0.10: precision 0.818  recall 0.984  F1 0.894
threshold 0.20: precision 0.824  recall 0.953  F1 0.884
threshold 0.50: precision 0.938  recall 0.938  F1 0.938
threshold 0.80: precision 1.000  recall 0.891  F1 0.942
threshold 0.95: precision 1.000  recall 0.859  F1 0.924
```

## Quick questions

### Interview questions

**Q1. Explain precision and recall to a non-technical manager.**
Precision: when the model raises an alarm, how often is it right? Recall: of all the real cases, how many did the model raise an alarm for?

**Q2. Why is F1 a harmonic mean instead of a plain average?**
The harmonic mean is dragged down by the smaller value, so a model cannot score well by being excellent at one and terrible at the other.

**Q3. How would you choose the threshold for a cancer screening model?**
Decide the minimum acceptable recall (for example 99%) on the validation set, then choose the highest threshold that still achieves it, to keep false alarms as low as possible.

### Check yourself

**1.** A model flags 50 emails as spam; 40 are really spam. Its precision is...
(a) 40% (b) 80% (c) 50% (d) can't tell

**2.** There are 100 fraud cases and the model catches 70. Its recall is...
(a) 70% (b) 30% (c) 100% (d) can't tell

**3.** Lowering the threshold usually...
(a) raises precision, lowers recall (b) raises recall, lowers precision (c) changes nothing (d) raises both

<details>
<summary><b>Answers</b></summary>

1. **(b) 80%.** Precision = 40 ÷ 50.
2. **(a) 70%.** Recall = 70 ÷ 100.
3. **(b) raises recall, lowers precision.** More cases are flagged: more caught, more false alarms.

</details>

---

Next: [Multi-class Metrics: Macro, Weighted and Micro F1](../02_Multiclass_Metrics/README.md)
