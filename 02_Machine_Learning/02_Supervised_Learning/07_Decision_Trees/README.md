# Decision Trees

> **Time:** about 16 minutes · **Notebook:** [open the notebook](07_decision_trees.ipynb)

## Meaning

A **decision tree** predicts by asking a series of yes/no questions about the features, such as "is petal length < 2.45 cm?", following the answers down the branches until it reaches a **leaf** that gives the prediction. The tree learns which question to ask at each step by choosing the split that makes the groups **purest**.

## Why we need it

- Easy to read and explain: you can follow the path of any prediction.
- Handles numbers and categories, needs no scaling, and captures interactions.
- It is the building block of random forests and gradient boosting.

## How it works

1. Start with all examples at the root.
2. Try every feature and cut-off; measure how mixed the two resulting groups are (**Gini impurity**).
3. Keep the split that reduces impurity the most.
4. Repeat inside each branch until a stopping rule (max depth, minimum samples).
5. A leaf predicts its majority class (or average value for regression).

## Architecture

<!-- visual: ml-decision-tree -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/02_Supervised_Learning/07_Decision_Trees/) to play, pause, step and change the settings.

**Try this:** play to watch splits appear one by one: each split cuts the plot into rectangles and adds a node to the tree. Hover over the plot to highlight the path a point takes. Raise *max depth* and the rectangles become smaller and fit noise.

## Input → output

| Input | Output |
|---|---|
| Features of an example | The leaf it lands in: a class (or a number) and the path of questions |

## Formula

$$
\text{Gini}(S) = 1 - \sum_{c} p_c^2, \qquad \text{gain} = \text{Gini}(S) - \tfrac{|S_L|}{|S|}\text{Gini}(S_L) - \tfrac{|S_R|}{|S|}\text{Gini}(S_R)
$$

- $p_c$: share of class c in the group
- $S_L, S_R$: the left and right groups after a split
- $\text{Gini} = 0$: a perfectly pure group

## When to use it

- You need a model a person can read and audit.
- Mixed feature types and non-linear interactions.
- On its own a deep tree overfits; use limits, or move to a forest or boosting for accuracy.

## Example

On the iris flowers, a depth-2 tree asks about petal width, then petal length, and classifies about 96% of test flowers correctly, with rules a botanist can read.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Readable rules | Deep trees overfit badly |
| No scaling needed | Unstable: small data changes can change the whole tree |
| Captures non-linear patterns and interactions | Boundaries are boxy (axis-aligned) |

## Common mistakes

- Growing the tree with no depth limit and trusting its 100% training accuracy.
- Reading feature importance from one unstable tree as the truth.
- Expecting smooth predictions for regression; trees give steps.

## Python implementation

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

iris = load_iris()
X_tr, X_te, y_tr, y_te = train_test_split(iris.data, iris.target, test_size=0.3, stratify=iris.target, random_state=1)
tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X_tr, y_tr)
print(export_text(tree, feature_names=list(iris.feature_names)))
print("test accuracy:", round(tree.score(X_te, y_te), 3))

# Gini impurity by hand for the root
import numpy as np
p = np.bincount(y_tr) / len(y_tr)
print("root Gini:", round(1 - (p ** 2).sum(), 3))

# Depth vs accuracy: deep trees memorise
for d in [1, 2, 3, 5, None]:
    t = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X_tr, y_tr)
    print(f"max_depth={str(d):4}  leaves {t.get_n_leaves():2d}  train {t.score(X_tr, y_tr):.3f}  test {t.score(X_te, y_te):.3f}")
```

Output:

```text
|--- petal width (cm) <= 0.75
|   |--- class: 0
|--- petal width (cm) >  0.75
|   |--- petal length (cm) <= 4.75
|   |   |--- class: 1
|   |--- petal length (cm) >  4.75
|   |   |--- class: 2

test accuracy: 0.956
root Gini: 0.667
max_depth=1     leaves  2  train 0.667  test 0.667
max_depth=2     leaves  3  train 0.952  test 0.956
max_depth=3     leaves  4  train 0.952  test 0.978
max_depth=5     leaves  8  train 0.990  test 0.978
max_depth=None  leaves  9  train 1.000  test 0.978
```

## Quick questions

### Interview questions

**Q1. How does a tree choose a split?**
It tries every feature and threshold, and keeps the one that most reduces impurity (Gini or entropy) for classification, or variance for regression.

**Q2. How do you stop a tree from overfitting?**
Limit max depth, require a minimum number of samples per leaf, prune after growing, or average many trees (random forest).

**Q3. Why don't trees need feature scaling?**
Each split compares one feature to a threshold; changing the units moves the threshold but not which examples go left or right.

### Check yourself

**1.** A Gini impurity of 0 means the group is...
(a) perfectly mixed (b) pure (one class) (c) empty (d) half and half

**2.** Which change reduces overfitting in a tree?
(a) deeper trees (b) a smaller min_samples_leaf (c) a lower max_depth (d) removing the test set

**3.** A tree's decision boundaries in 2-D are made of...
(a) circles (b) axis-aligned rectangles (c) diagonal lines only (d) smooth curves

<details>
<summary><b>Answers</b></summary>

1. **(b) pure (one class).** Only one class is present.
2. **(c) a lower max_depth.** Shallower trees are simpler.
3. **(b) axis-aligned rectangles.** Each split cuts along one feature.

</details>

---

Previous: [Support Vector Machines (SVM)](../06_Support_Vector_Machines/README.md)
