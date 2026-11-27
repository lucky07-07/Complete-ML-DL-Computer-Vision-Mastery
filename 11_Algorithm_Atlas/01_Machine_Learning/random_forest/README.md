# Random Forest

**Trains many decision trees on random variations of the data and lets them vote.**

<!-- visual: random-forest -->

| Type | Input → output | Learns |
|---|---|---|
| Supervised · classification or regression | features → class (vote) or number (average) | many independent decision trees |

## How it works

1. Draw a bootstrap sample: rows picked at random, with replacement.
2. Grow a deep tree on it, choosing from a random subset of features at each split.
3. Repeat for hundreds of trees.
4. Predict with the majority vote (or the average).

$$
\hat{y}(x) = \text{majority}\{T_1(x), \dots, T_B(x)\}
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Tabular data, as a strong default with little tuning | You need a tiny, fast or fully explainable model |
| You want feature importances for free | Data is images, audio or text (use neural networks) |

## Try it

```python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
tree = DecisionTreeClassifier(random_state=0).fit(X_tr, y_tr)
forest = RandomForestClassifier(n_estimators=300, random_state=0).fit(X_tr, y_tr)
print("one tree, test accuracy:", round(tree.score(X_te, y_te), 3))
print("forest,   test accuracy:", round(forest.score(X_te, y_te), 3))
```

```text
one tree, test accuracy: 0.881
forest,   test accuracy: 0.972
```

## Watch out

- More trees never overfits by itself, it only costs time.
- Trees are trained independently, so this parallelises well.

**Related:** [Decision Tree](../decision_tree/README.md) · [Gradient Boosting](../gradient_boosting/README.md)

[All algorithms](../../README.md)
