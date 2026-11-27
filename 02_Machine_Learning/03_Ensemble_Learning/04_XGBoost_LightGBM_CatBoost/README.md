# XGBoost, LightGBM and CatBoost

> **Time:** about 16 minutes · **Notebook:** [open the notebook](04_xgboost_lightgbm_catboost.ipynb) · **Helpful background (optional):** [Gradient Boosting](../03_Gradient_Boosting/README.md)

## Meaning

**XGBoost**, **LightGBM** and **CatBoost** are fast, well-engineered gradient boosting libraries. All three build trees on the residual idea, add **regularisation** to each tree, and speed things up by sorting feature values into **bins** (histograms). They differ mainly in how they grow trees and handle categories:

- **XGBoost** grows trees **level by level** (balanced) and penalises complex trees.
- **LightGBM** grows trees **leaf by leaf**, always splitting the leaf with the largest gain, which is very fast on big data.
- **CatBoost** handles **categorical features** natively with ordered target statistics and uses symmetric trees.

## Why we need it

- They are much faster than basic gradient boosting and scale to millions of rows.
- Built-in regularisation, missing-value handling and early stopping.
- They win most competitions on tabular data.

## How it works

1. Bin each feature into a histogram (for example 255 bins), so split search is fast.
2. Grow a tree: level-wise (XGBoost) or leaf-wise (LightGBM) or symmetric (CatBoost).
3. Score each split by its gain in the regularised objective (gradient and hessian sums).
4. Shrink the tree by the learning rate and add it to the model.
5. Stop early when the validation score stops improving.

## Architecture

<!-- visual: ml-tree-growth -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/03_Ensemble_Learning/04_XGBoost_LightGBM_CatBoost/) to play, pause, step and change the settings.

**Try this:** both trees may make the same number of splits. Level-wise fills each level before going deeper; leaf-wise chases the biggest gain and grows lopsided. Compare the training errors as splits are added, and lower *number of splits allowed* to see the difference at small sizes.

## Input → output

| Input | Output |
|---|---|
| A table (numeric, missing and categorical values) | A boosted tree ensemble with probabilities or numbers |

## Formula

$$
\text{Obj} = \sum_i L(y_i, \hat y_i) + \sum_k \Big(\gamma T_k + \tfrac12 \lambda \lVert w_k \rVert^2\Big), \qquad \text{gain} = \tfrac12\Big[\tfrac{G_L^2}{H_L+\lambda} + \tfrac{G_R^2}{H_R+\lambda} - \tfrac{(G_L+G_R)^2}{H_L+H_R+\lambda}\Big] - \gamma
$$

- $T_k$: number of leaves in tree k
- $w_k$: leaf values of tree k
- $G, H$: sums of gradients and second derivatives in a leaf
- $\gamma, \lambda$: penalties for extra leaves and large leaf values

## When to use it

- XGBoost: a robust default with many tuning options.
- LightGBM: very large datasets or when training speed matters most.
- CatBoost: many categorical columns (city, product ID) with little preprocessing.

## Example

On the breast cancer data, all three libraries reach about the same test accuracy in a second or less. On a real project with 10 million rows LightGBM is usually fastest, and with dozens of text categories CatBoost needs the least preparation.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Fast, scalable, accurate | Many hyperparameters |
| Regularisation and early stopping built in | Leaf-wise growth can overfit small data |
| Handle missing values automatically | Less interpretable than a single tree |

## Common mistakes

- Leaving `num_leaves` high in LightGBM on a small dataset.
- Label-encoding categories as numbers for XGBoost without thinking; consider CatBoost or one-hot encoding.
- Not using early stopping with a validation set.

## Python implementation

```python
import time, warnings
warnings.filterwarnings("ignore")
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

models = {
    "XGBoost (level-wise)": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=0),
    "LightGBM (leaf-wise)": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=8, random_state=0, verbose=-1),
    "CatBoost (symmetric)": CatBoostClassifier(iterations=300, learning_rate=0.05, depth=3, random_seed=0, verbose=0),
}
for name, m in models.items():
    t = time.time(); m.fit(X_tr, y_tr)
    print(f"{name:22} test accuracy {m.score(X_te, y_te):.3f}")

# Early stopping: keep adding trees only while the validation score improves
X_a, X_val, y_a, y_val = train_test_split(X_tr, y_tr, test_size=0.25, stratify=y_tr, random_state=0)
xgb = XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=3, early_stopping_rounds=50, eval_metric="logloss", random_state=0)
xgb.fit(X_a, y_a, eval_set=[(X_val, y_val)], verbose=False)
print("trees kept by early stopping:", xgb.best_iteration + 1, " test accuracy:", round(xgb.score(X_te, y_te), 3))
```

Output:

```text
XGBoost (level-wise)   test accuracy 0.953
LightGBM (leaf-wise)   test accuracy 0.930
CatBoost (symmetric)   test accuracy 0.947
trees kept by early stopping: 501  test accuracy: 0.93
```

## Quick questions

### Interview questions

**Q1. What is the difference between level-wise and leaf-wise tree growth?**
Level-wise splits all leaves at one depth before going deeper, giving balanced trees. Leaf-wise always splits the single leaf with the largest gain, giving deeper, unbalanced trees that reduce loss faster but can overfit small data.

**Q2. Why do these libraries bin features into histograms?**
Split search then only checks bin edges (for example 255) instead of every unique value, which is much faster and uses less memory, with almost no loss in accuracy.

**Q3. Why is CatBoost good with categorical features?**
It encodes categories with ordered target statistics, computed only from earlier rows in a random order, which avoids the target leakage of naive mean-encoding.

### Check yourself

**1.** Which library grows trees leaf-wise by default?
(a) XGBoost (b) LightGBM (c) CatBoost (d) scikit-learn's RandomForest

**2.** In XGBoost's objective, λ penalises...
(a) the number of rows (b) large leaf values (c) the learning rate (d) missing values

**3.** Early stopping stops adding trees when...
(a) training error is zero (b) the validation score stops improving (c) all features are used (d) time runs out

<details>
<summary><b>Answers</b></summary>

1. **(b) LightGBM.** LightGBM chooses the leaf with the largest gain.
2. **(b) large leaf values.** It is an L2 penalty on leaf weights.
3. **(b) the validation score stops improving.** It picks the number of trees from validation data.

</details>

---

Previous: [Gradient Boosting](../03_Gradient_Boosting/README.md) · Next: [Voting and Stacking](../05_Voting_and_Stacking/README.md)
