# ROC and Precision-Recall Curves

> **Time:** about 15 minutes · **Notebook:** [open the notebook](03_roc_and_pr_curves.ipynb)

## Meaning

Instead of judging a classifier at one threshold, sweep the threshold from high to low and record what happens:

- The **ROC curve** plots the true-positive rate (recall) against the false-positive rate. **ROC-AUC** is the area under it: the probability that a random positive gets a higher score than a random negative. 0.5 = guessing, 1.0 = perfect.
- The **precision-recall (PR) curve** plots precision against recall. Its area, **average precision (AP)**, is more informative when positives are rare; its baseline is the share of positives.

## Why we need it

- They measure how well the model **ranks** examples, independent of any one threshold.
- They let you pick a threshold that fits your costs afterwards.
- PR curves expose weak models on rare-event problems where ROC looks flattering.

## How it works

1. Sort the examples by score, highest first.
2. Lower the threshold past one example at a time and update TP and FP counts.
3. Plot (FPR, TPR) for ROC and (recall, precision) for PR.
4. Compute the area under each curve.

## Architecture

<!-- visual: ml-roc-pr -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/06_Model_Evaluation/03_ROC_and_PR_Curves/) to play, pause, step and change the settings.

**Try this:** press play to sweep the threshold and watch both curves being traced. Then set *share of positives* to 5%: ROC-AUC barely changes (about 0.93) but PR-AUC falls from about 0.77 to about 0.59, because precision suffers when positives are rare. Set *separation* to 0 and ROC-AUC drops to about 0.5.

## Input → output

| Input | Output |
|---|---|
| True labels and model scores | A ROC curve and a PR curve, with their areas (ROC-AUC, AP) |

## Formula

$$
\text{TPR} = \frac{TP}{TP + FN}, \quad \text{FPR} = \frac{FP}{FP + TN}, \quad \text{AUC} = P(\text{score}(x^+) > \text{score}(x^-))
$$

- $\text{TPR}$: true-positive rate = recall
- $\text{FPR}$: false-positive rate: share of negatives wrongly flagged
- $x^+, x^-$: a random positive and a random negative example

## When to use it

- **ROC-AUC:** comparing rankers when both classes matter and are not extremely imbalanced.
- **PR-AUC / AP:** rare positives (fraud, disease, search results).
- Use the curve itself to pick an operating threshold.

## Example

On a synthetic fraud-like problem with 2.5% positives (code below), logistic regression has an ROC-AUC of 0.75, which sounds respectable, but its average precision is only 0.076. To catch 80% of the positives it must flag 55% of the negatives. Random scores get ROC-AUC 0.54 and AP 0.03 (about the positive rate).

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Threshold-free summary | A single area hides where on the curve the model is good |
| ROC-AUC has a clear ranking meaning | ROC can look optimistic with heavy imbalance |
| PR curves are honest on rare events | Neither measures calibration (are the probabilities right?) |

## Common mistakes

- Comparing PR-AUC values across datasets with different positive rates.
- Computing AUC from hard 0/1 predictions instead of scores.
- Thinking a high AUC means the probabilities are well calibrated.

## Python implementation

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

X, y = make_classification(n_samples=20000, n_features=10, n_informative=4, weights=[0.98], flip_y=0.01, class_sep=0.8, random_state=1)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
print("share of positives in test:", round(y_te.mean(), 4))

score = LogisticRegression(max_iter=1000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
print(f"logistic regression: ROC-AUC {roc_auc_score(y_te, score):.3f}   average precision {average_precision_score(y_te, score):.3f}")
rand = np.random.default_rng(0).random(len(y_te))
print(f"random scores:       ROC-AUC {roc_auc_score(y_te, rand):.3f}   average precision {average_precision_score(y_te, rand):.3f}")

fpr, tpr, thr = roc_curve(y_te, score)
i = np.argmax(tpr >= 0.8)
print(f"to catch 80% of positives: threshold {thr[i]:.3f}, false-positive rate {fpr[i]:.3f}")
```

Output:

```text
share of positives in test: 0.0245
logistic regression: ROC-AUC 0.746   average precision 0.076
random scores:       ROC-AUC 0.539   average precision 0.030
to catch 80% of positives: threshold 0.015, false-positive rate 0.551
```

## Quick questions

### Interview questions

**Q1. What does an ROC-AUC of 0.8 mean?**
If you pick one random positive and one random negative, the model gives the positive the higher score 80% of the time.

**Q2. When prefer the PR curve over ROC?**
When positives are rare and you care about the quality of the flagged cases. False positives matter there, and the PR curve reflects them directly through precision.

**Q3. Can a model have high ROC-AUC but poor precision?**
Yes. With very few positives, even a small false-positive rate means many false alarms compared with true positives.

### Check yourself

**1.** A model that scores at random has ROC-AUC of about...
(a) 0 (b) 0.5 (c) 1 (d) the positive rate

**2.** The baseline of a PR curve is...
(a) 0.5 (b) the share of positives (c) 1 (d) the AUC

**3.** ROC curves plot TPR against...
(a) precision (b) FPR (c) accuracy (d) threshold

<details>
<summary><b>Answers</b></summary>

1. **(b) 0.5.** Its ROC curve is the diagonal.
2. **(b) the share of positives.** A random model's precision equals the positive rate.
3. **(b) FPR.** False-positive rate on the x-axis.

</details>

---

Previous: [Multi-class Metrics: Macro, Weighted and Micro F1](../02_Multiclass_Metrics/README.md) · Next: [Log Loss (Cross-Entropy)](../04_Log_Loss/README.md)
