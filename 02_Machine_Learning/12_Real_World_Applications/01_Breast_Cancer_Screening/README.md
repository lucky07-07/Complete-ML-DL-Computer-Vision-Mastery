# Case Study: Breast Cancer Screening

> **Time:** about 16 minutes · **Notebook:** [open the notebook](01_breast_cancer_screening.ipynb)

## Meaning

A screening model looks at measurements of a breast tumour (from a scan of a cell sample) and estimates the **probability that it is malignant**. The model is only half of the system. Someone must decide **above which probability** a patient is sent for further tests: the **threshold**.

The two mistakes do not cost the same:

- A **missed cancer** (false negative) can cost a life.
- A **false alarm** (false positive) costs a biopsy and worry.

So the threshold should not be 0.5 by default. It should minimise the **total cost**, which needs a number from the doctors: *how many false alarms is one missed cancer worth?*

## Why we need it

- Most real classification problems have unequal costs: fraud, medical tests, safety alarms.
- Shows the gap between a good model (high AUC) and a good decision.
- Teaches choosing the threshold on validation data, never on the test set.

## How it works

1. Define the positive class (malignant) and the cost of each mistake with the domain experts.
2. Train a calibrated probabilistic model (logistic regression with scaling).
3. Get out-of-fold probabilities on the training set with cross-validation.
4. Choose the threshold that minimises cost on those out-of-fold probabilities.
5. Report missed cases, false alarms and cost on the untouched test set.

## Architecture

<!-- visual: ml-app-screening -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/12_Real_World_Applications/01_Breast_Cancer_Screening/) to play, pause, step and change the settings.

**Try this:** each dot is a test patient, placed by the model's probability (orange = malignant). The red curve is the total cost at each threshold. If a missed cancer costs 10 false alarms, the cheapest threshold for these patients is 0.03: 0 missed cancers and 24 false alarms (cost 24), against 4 missed and 4 false alarms at 0.50 (cost 44). Set the cost to 1 and the best threshold moves up to 0.63 (cost 5 vs 8). This picture picks the threshold *on the test patients themselves* to show the idea; the code below does it properly on training data, and the gain is smaller.

## Input → output

| Input | Output |
|---|---|
| 30 measurements of a tumour sample | A probability of malignancy, and a yes/no referral after applying the chosen threshold |

## Formula

$$
\text{cost}(t) = c_{\text{miss}} \cdot FN(t) + c_{\text{alarm}} \cdot FP(t), \qquad t^* = \arg\min_t \text{cost}(t)
$$

- $t$: the decision threshold
- $FN(t), FP(t)$: missed cancers and false alarms at that threshold
- $c_{\text{miss}}, c_{\text{alarm}}$: cost of each mistake (only the ratio matters)

## When to use it

- Any yes/no decision where the two mistakes have different consequences.
- When the model outputs reasonably calibrated probabilities.
- Always together with experts: the cost ratio is a medical or business judgement, not a technical one.

## Example

On the Wisconsin breast cancer data (code below; 569 patients, 30 features), logistic regression reaches a test ROC AUC of 0.992. The threshold is chosen on out-of-fold training predictions. If a miss costs as much as one false alarm, it picks 0.43: 3 missed and 5 false alarms on the 171 test patients (cost 8, the same as at 0.50). If a miss costs 10 or 50 false alarms, it picks 0.15: 3 missed and 13 false alarms, for a cost of 43 instead of 44 (miss = 10) and 163 instead of 204 (miss = 50). One cancer fewer is missed, at the price of 9 more biopsies.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Turns a model into a decision that reflects real costs | Needs an agreed cost ratio |
| Simple and transparent | Depends on calibration and on the disease rate staying the same |
| Works with any probabilistic classifier | Small test sets make the numbers noisy |

## Common mistakes

- Choosing the threshold on the test set and then reporting its result as unbiased (the illustration above does this on purpose).
- Reporting accuracy alone, which hides the missed cancers.
- Forgetting that a model trained in one hospital may be miscalibrated in another.

## Python implementation

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score

data = load_breast_cancer()
X, y = data.data, 1 - data.target            # 1 = malignant (the class we must not miss)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
print(f"train {len(y_tr)} patients ({y_tr.sum()} malignant), test {len(y_te)} ({y_te.sum()} malignant)")
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
# out-of-fold probabilities on the training set: used to CHOOSE the threshold
p_oof = cross_val_predict(model, X_tr, y_tr, cv=5, method="predict_proba")[:, 1]
model.fit(X_tr, y_tr)
p_te = model.predict_proba(X_te)[:, 1]
print("test ROC AUC:", round(roc_auc_score(y_te, p_te), 3))

def cost(y, p, thr, miss_cost):
    tn, fp, fn, tp = confusion_matrix(y, p >= thr, labels=[0, 1]).ravel()
    return miss_cost * fn + fp, fn, fp

grid = np.round(np.arange(0.01, 0.99, 0.01), 2)
for miss_cost in [1, 10, 50]:
    best = min(grid, key=lambda t: cost(y_tr, p_oof, t, miss_cost)[0])     # chosen on TRAINING data
    c_best, fn_b, fp_b = cost(y_te, p_te, best, miss_cost)
    c_half, fn_h, fp_h = cost(y_te, p_te, 0.5, miss_cost)
    print(f"a miss costs {miss_cost:2d} false alarms -> threshold {best:.2f}: test missed {fn_b}, false alarms {fp_b}, cost {c_best}"
          f"   |  threshold 0.50: missed {fn_h}, false alarms {fp_h}, cost {c_half}")
```

Output:

```text
train 398 patients (148 malignant), test 171 (64 malignant)
test ROC AUC: 0.992
a miss costs  1 false alarms -> threshold 0.43: test missed 3, false alarms 5, cost 8   |  threshold 0.50: missed 4, false alarms 4, cost 8
a miss costs 10 false alarms -> threshold 0.15: test missed 3, false alarms 13, cost 43   |  threshold 0.50: missed 4, false alarms 4, cost 44
a miss costs 50 false alarms -> threshold 0.15: test missed 3, false alarms 13, cost 163   |  threshold 0.50: missed 4, false alarms 4, cost 204
```

## Quick questions

### Interview questions

**Q1. Why not always use a threshold of 0.5?**
0.5 minimises errors only when both mistakes cost the same and the probabilities are calibrated. With unequal costs, the best threshold is lower for the costly-to-miss class.

**Q2. Why choose the threshold with cross-validation on the training data?**
Choosing it on the test set fits the threshold to those exact patients, so the reported cost is optimistic. Out-of-fold predictions give honest probabilities for every training patient.

**Q3. What should you report to doctors?**
Sensitivity (share of cancers caught), the number of false alarms per 100 patients, and how these change with the threshold, not just accuracy or AUC.

### Check yourself

**1.** If a missed cancer is far worse than a false alarm, the threshold should be...
(a) raised (b) lowered (c) kept at 0.5 (d) set to 1

**2.** The threshold should be chosen on...
(a) the test set (b) validation or out-of-fold training predictions (c) the cost of the model (d) the number of features

**3.** A model with AUC 0.99...
(a) needs no threshold (b) still needs a threshold chosen from the costs (c) never misses a cancer (d) is always calibrated

<details>
<summary><b>Answers</b></summary>

1. **(b) lowered.** Refer more patients to catch more cancers.
2. **(b) validation or out-of-fold training predictions.** The test set is for the final report only.
3. **(b) still needs a threshold chosen from the costs.** AUC measures ranking, not the decision.

</details>

---

Next: [Case Study: Predicting Diabetes Progression](../02_Diabetes_Progression/README.md)
