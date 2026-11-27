# Data Leakage

> **Time:** about 13 minutes · **Notebook:** [open the notebook](06_data_leakage.ipynb)

## Meaning

**Data leakage** happens when information that would not be available at prediction time sneaks into training or into the evaluation. The result is a model that looks excellent in testing and fails in real use.

Two common kinds:

- **Train-test contamination:** a step that learns from data (scaling, imputing, feature selection, target encoding, oversampling) is fitted on all rows before splitting, so the validation rows influence the model.
- **Target leakage:** a feature that is only known after the outcome, or is computed from the target (for example, "treatment given" when predicting the diagnosis).

## Why we need it

- It is one of the most common reasons real projects fail after deployment.
- It makes every comparison and every reported number untrustworthy.
- It is easy to cause and hard to notice without discipline.

## How it works

1. Split the data first; put every learned step inside a **Pipeline** so it is fitted on training folds only.
2. For each feature, ask: "Would I know this at the moment I make the prediction?"
3. Split by group (patient, user) and by time where relevant.
4. Be suspicious of near-perfect scores; check feature importances for surprises.

## Architecture

<!-- visual: ml-leakage -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/06_Model_Evaluation/06_Data_Leakage/) to play, pause, step and change the settings.

**Try this:** the features are pure random numbers, so honest accuracy must be about 50%. Selecting the top 10 features on all rows first gives about 87% cross-validated accuracy; doing the same selection inside each fold gives about 47%. Lower the number of random features to 100: the leak shrinks but does not go away.

## Input → output

| Input | Output |
|---|---|
| A modelling pipeline and its evaluation | An honest performance estimate (or a warning that the estimate is inflated) |

## Formula

$$
\text{honest: } \hat{f} = \text{fit}\big(\text{prep fitted on } D_{\text{train}}\big), \quad \text{score on } D_{\text{val}} \text{ that was never seen by any fitted step}
$$

- $D_{\text{train}}, D_{\text{val}}$: training and validation rows
- $\text{prep}$: any step that learns from data: scaler, imputer, selector, encoder

## When to use it

- Always: every evaluation should be checked for leakage.
- Especially with many features and few rows, with time-ordered or grouped data, and with heavy preprocessing.

## Example

The code below repeats the visual's experiment with scikit-learn on 100 rows and 5,000 random features: selecting features before cross-validation scores 85%, while the same steps inside a Pipeline score 48% (chance). A second example adds a feature computed from the target and the score jumps to 100%.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Pipelines make the correct approach automatic | Leaks are easy to miss |
| Leak checks are cheap | Some leaks (time, groups) need domain knowledge to spot |
| Prevents embarrassing production failures | Correct evaluation often gives lower, less exciting scores |

## Common mistakes

- Scaling or imputing the whole dataset before train_test_split.
- Oversampling (SMOTE) before splitting, so copies of a row appear in both train and validation.
- Random splits on data with duplicates, patients or time order.

## Python implementation

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 5000))            # pure noise
y = rng.integers(0, 2, size=100)            # random labels: nothing to learn

X_leaky = SelectKBest(f_classif, k=20).fit_transform(X, y)   # selection saw every row
leaky = cross_val_score(LogisticRegression(max_iter=1000), X_leaky, y, cv=5).mean()
honest = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)), X, y, cv=5).mean()
print(f"selection before CV (leaky): {leaky:.3f}")
print(f"selection inside CV (pipeline): {honest:.3f}")

# target leakage: a column computed from the outcome
leak_col = y + rng.normal(0, 0.1, size=100)
X_target_leak = np.c_[X[:, :5], leak_col]
print("with a target-derived feature:", cross_val_score(LogisticRegression(), X_target_leak, y, cv=5).mean())
```

Output:

```text
selection before CV (leaky): 0.850
selection inside CV (pipeline): 0.480
with a target-derived feature: 1.0
```

## Quick questions

### Interview questions

**Q1. Give an example of target leakage in a hospital dataset.**
Predicting whether a patient has pneumonia using "took antibiotics": antibiotics are given after the diagnosis, so the feature reveals the answer and will not be available when the prediction is needed.

**Q2. How does a Pipeline prevent leakage?**
Inside cross-validation, the whole pipeline is fitted on the training folds only, so the scaler, imputer or selector never sees the validation fold.

**Q3. Your model scores 99.8%. What do you check?**
Duplicates between train and test, features that are only known after the outcome, IDs or timestamps that encode the label, preprocessing fitted before the split, and group or time splitting.

### Check yourself

**1.** Which step must be fitted inside cross-validation?
(a) loading the CSV (b) feature selection (c) printing the shape (d) setting a random seed

**2.** Fitting a scaler on all rows before splitting is...
(a) fine (b) train-test contamination (c) target leakage (d) stratification

**3.** A feature known only after the outcome causes...
(a) target leakage (b) underfitting (c) class imbalance (d) scaling problems

<details>
<summary><b>Answers</b></summary>

1. **(b) feature selection.** It learns from the labels.
2. **(b) train-test contamination.** Validation rows influence the scaling statistics.
3. **(a) target leakage.** It will not exist at prediction time.

</details>

---

Previous: [Cross-Validation](../05_Cross_Validation/README.md) · Next: [Class Imbalance](../07_Class_Imbalance/README.md)
