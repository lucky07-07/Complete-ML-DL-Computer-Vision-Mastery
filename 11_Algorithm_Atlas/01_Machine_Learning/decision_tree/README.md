# Decision Tree

**Predicts by asking a short series of yes/no questions about the features, like a flowchart.**

<!-- visual: decision-tree -->

| Type | Input → output | Learns |
|---|---|---|
| Supervised · classification or regression | features → class or number | which questions to ask, in which order |

## How it works

1. Try every feature and every threshold: "is x < t?".
2. Keep the question that makes the two groups purest (lowest Gini impurity).
3. Repeat inside each group.
4. Stop at a maximum depth or when groups are pure. Each leaf predicts its majority (or mean).

$$
\text{Gini} = 1 - \textstyle\sum_c p_c^2 \qquad \text{pick the split with the largest drop in weighted Gini}
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| You need rules a person can read | You want the best accuracy from a single model (use a forest or boosting) |
| Features are mixed types and unscaled (trees do not care) | Data is tiny and noisy (deep trees memorise it) |

## Try it

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
for depth in (1, 3, None):
    m = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X_tr, y_tr)
    print(f"max_depth={str(depth):>4}: train {m.score(X_tr, y_tr):.3f}  test {m.score(X_te, y_te):.3f}")
```

```text
max_depth=   1: train 0.923  test 0.881
max_depth=   3: train 0.977  test 0.937
max_depth=None: train 1.000  test 0.881
```

## Watch out

- Unlimited depth reaches 100% training accuracy: that is memorising, not learning.
- Boundaries are always made of horizontal and vertical steps.

**Related:** [Random Forest](../random_forest/README.md) · [Gradient Boosting](../gradient_boosting/README.md)

[All algorithms](../../README.md)
