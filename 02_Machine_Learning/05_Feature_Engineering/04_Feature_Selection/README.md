# Feature Selection

> **Time:** about 14 minutes · **Notebook:** [open the notebook](04_feature_selection.ipynb)

## Meaning

**Feature selection** chooses a subset of the input features. Fewer, better features give simpler, faster models that overfit less and are easier to explain.

Three families:

- **Filter methods** score each feature on its own (correlation, mutual information, an ANOVA F-test) and keep the top ones.
- **Wrapper methods** try subsets with a real model: **forward selection** adds features one at a time, **backward elimination** removes them, **RFE** repeatedly drops the weakest.
- **Embedded methods** select while training: lasso sets weights to exactly zero; tree models give importances.

## Why we need it

- Irrelevant features add noise and give the model more ways to overfit.
- Fewer features mean faster training and cheaper data collection.
- A short list of features is easier to explain to people.

## How it works

1. Remove obvious junk first: constant columns, IDs, exact duplicates.
2. Use a quick filter to rank features.
3. Use forward selection, RFE or lasso to pick a subset judged by **validation** performance.
4. Do the selection inside cross-validation, never on the whole dataset.

## Architecture

<!-- visual: ml-feature-selection -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/05_Feature_Engineering/04_Feature_Selection/) to play, pause, step and change the settings.

**Try this:** the filter bars rank *f3* (a noisy copy of f0) as the second-best feature, but forward selection adds it only 6th because once f0 is in, f3 adds almost nothing. Training R² keeps rising with every extra feature, while validation R² peaks at 5 features and then slowly falls.

## Input → output

| Input | Output |
|---|---|
| A table with many candidate features and the target | A smaller list of chosen features (and a model trained on them) |

## Formula

$$
S_{k+1} = S_k \cup \{\arg\max_{j \notin S_k} \; \text{score}_{\text{val}}(S_k \cup \{j\})\}
$$

- $S_k$: the set of features chosen after k steps
- $\text{score}_{\text{val}}$: validation score of a model trained on those features

## When to use it

- Many features compared with rows (genes, text, sensor channels).
- When you need a small, explainable model.
- When collecting each feature costs money or time.

## Example

The breast-cancer dataset has 30 features. With all 30, a scaled logistic regression reaches 97.9% cross-validated accuracy. A filter (ANOVA F-test) keeping only the best 5 still reaches 94.7%, and 10 features give 96.0%. Recursive feature elimination keeps 26 features and scores about the same as all 30 (98.2%): here most features carry some signal.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Less overfitting | Wrapper methods are slow (many models to train) |
| Faster, cheaper, simpler models | Filters miss interactions and redundancy |
| Easier to explain | Selection itself can overfit if done outside cross-validation |

## Common mistakes

- Selecting features on the full dataset and then cross-validating: a classic leak (see the Data Leakage lesson).
- Dropping correlated features blindly: sometimes both carry useful signal.
- Trusting one run: selected subsets can change a lot between folds.

## Python implementation

```python
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectKBest, f_classif, RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
print(f"all 30 features:       accuracy {cross_val_score(base, X, y, cv=cv).mean():.3f}")

for k in [2, 5, 10]:
    pipe = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k), LogisticRegression(max_iter=2000))
    print(f"filter, best {k:2d}:       accuracy {cross_val_score(pipe, X, y, cv=cv).mean():.3f}")

rfe = RFECV(LogisticRegression(max_iter=2000), cv=cv, min_features_to_select=1)
rfe.fit(StandardScaler().fit_transform(X), y)
print("RFECV keeps", rfe.n_features_, "features; its best CV accuracy:", round(rfe.cv_results_["mean_test_score"].max(), 3))
```

Output:

```text
all 30 features:       accuracy 0.979
filter, best  2:       accuracy 0.935
filter, best  5:       accuracy 0.947
filter, best 10:       accuracy 0.960
RFECV keeps 26 features; its best CV accuracy: 0.982
```

## Quick questions

### Interview questions

**Q1. Filter or wrapper method?**
Filters are fast and model-free but judge each feature alone. Wrappers test subsets with the real model, so they catch redundancy and interactions, at a much higher cost.

**Q2. How does lasso perform feature selection?**
Its L1 penalty pushes some weights to exactly zero, which removes those features from the model.

**Q3. Why must selection happen inside cross-validation?**
If the selection sees the validation rows, it picks features that happen to fit them, and the score becomes optimistic.

### Check yourself

**1.** Forward selection starts with...
(a) all features (b) no features (c) a random half (d) only the target

**2.** A filter method scores features...
(a) one at a time (b) in all subsets (c) with the test set (d) by training a deep network

**3.** Training score keeps rising as features are added because...
(a) the data changes (b) more features always allow a closer fit to the training rows (c) of scaling (d) of the learning rate

<details>
<summary><b>Answers</b></summary>

1. **(b) no features.** It adds the most useful feature at each step.
2. **(a) one at a time.** That is what makes it fast, and blind to redundancy.
3. **(b) more features always allow a closer fit to the training rows.** Validation score is the one to watch.

</details>

---

Previous: [Handling Missing Values](../03_Missing_Values/README.md) · Next: [Feature Creation](../05_Feature_Creation/README.md)
