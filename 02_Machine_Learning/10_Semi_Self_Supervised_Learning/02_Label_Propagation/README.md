# Label Propagation

> **Time:** about 13 minutes · **Notebook:** [open the notebook](02_label_propagation.ipynb)

## Meaning

**Label propagation** builds a **graph**: every example (labelled or not) is a node, connected to its nearest neighbours. Each labelled node holds its label. Then, again and again, every unlabelled node takes on the **average label of its neighbours**, while labelled nodes keep theirs. Labels spread through dense regions and stop at gaps between clusters.

*Analogy:* news spreading in a town. A few people know something; each day, everyone hears it from their neighbours. Neighbourhoods connected by many streets get the news; a neighbourhood across the river, with no bridge, does not.

## Why we need it

- Uses the shape of the data: points in the same cluster or along the same curve should share a label.
- Can label curved clusters that a straight line or a single nearest labelled point gets wrong.
- Gives a label to every unlabelled training point at once (transductive learning).

## How it works

1. Connect each point to its k nearest neighbours (or weight every pair by distance).
2. Put a probability for each class on each node: 1 for its label if labelled, 0 otherwise.
3. Repeat: each node becomes the weighted average of its neighbours; reset the labelled nodes.
4. Stop when nothing changes; each node's label is its highest class.

## Architecture

<!-- visual: ml-label-propagation -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/10_Semi_Self_Supervised_Learning/02_Label_Propagation/) to play, pause, step and change the settings.

**Try this:** 6 labelled points on two interleaved moons. With 10 neighbours, label propagation gets 87.0% of points right, versus 68.0% for simply taking the nearest labelled point. Drop to 3 neighbours: the graph breaks into islands and only 190 of 200 points receive any label (77%). Raise to 15: accuracy is 88.5%, but 74 edges now cross between the moons, and those bridges are where labels can leak from one moon to the other.

## Input → output

| Input | Output |
|---|---|
| A few labelled points and many unlabelled ones | A label (and class probabilities) for every unlabelled point; a model for new points |

## Formula

$$
F \leftarrow D^{-1} W F, \quad F_{\text{labelled}} \leftarrow Y_{\text{labelled}}
$$

- $W$: edge weights between points (1 for neighbours, or a distance-based weight)
- $D$: diagonal matrix of each node's total edge weight, so each update is an average
- $F$: each node's class probabilities
- $Y$: the known labels

## When to use it

- Clusters or curved shapes in the data match the classes (the cluster assumption).
- Small to medium datasets: the graph grows with the square of the number of points.
- Avoid when classes overlap with no gap between them, or distances are meaningless (raw high-dimensional data).

## Example

On two moons with 400 points and only 6 labels (code below), taking the nearest labelled point gets 85.8% right. Label propagation with 7 neighbours gets 98.0% and with 15 gets 98.5%. With 3 neighbours the graph is too sparse (59.5%), and with 60 it connects the moons to each other (90.8%). On the digits with 40 labels, the 1-NN baseline scores 85.2% on the test set, while label propagation labels the unlabelled training images 93.8% correctly and scores 92.8% on the test set.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Uses the structure of the unlabelled data | Memory grows fast with the number of points |
| Handles curved clusters | Sensitive to the distance measure and k |
| Few settings (mainly the number of neighbours) | Fails when classes are not separated by a gap |

## Common mistakes

- Choosing k too small (disconnected graph) or too large (edges between classes).
- Not scaling features, so one feature dominates the distances.
- Running it on raw pixels of large images, where nearest neighbours are not meaningful.

## Python implementation

```python
import numpy as np
from sklearn.datasets import load_digits, make_moons
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.semi_supervised import LabelPropagation

X, y = make_moons(n_samples=400, noise=0.1, random_state=0)
rng = np.random.default_rng(1)
lab = np.r_[rng.choice(np.where(y == 0)[0], 3, replace=False), rng.choice(np.where(y == 1)[0], 3, replace=False)]
y_partial = np.full(len(y), -1)
y_partial[lab] = y[lab]
knn = KNeighborsClassifier(1).fit(X[lab], y[lab])
print("two moons, 6 labels out of 400 points")
print("  nearest labelled point:            ", round((knn.predict(X) == y).mean(), 3))
for k in [3, 7, 15, 60]:
    lp = LabelPropagation(kernel="knn", n_neighbors=k, max_iter=5000).fit(X, y_partial)
    print(f"  label propagation, {k:2d} neighbours:  ", round((lp.transduction_ == y).mean(), 3))

X, y = load_digits(return_X_y=True)
X = X / 16.0
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
lab = np.random.default_rng(0).choice(len(y_tr), 40, replace=False)
y_partial = np.full(len(y_tr), -1)
y_partial[lab] = y_tr[lab]
knn = KNeighborsClassifier(1).fit(X_tr[lab], y_tr[lab])
lp = LabelPropagation(kernel="knn", n_neighbors=10, max_iter=5000).fit(X_tr, y_partial)
unl = y_partial == -1
print("digits, 40 labels out of 1257")
print("  1-NN on the 40 labels, test accuracy:    ", round(knn.score(X_te, y_te), 3))
print("  propagated labels on unlabelled rows:    ", round((lp.transduction_[unl] == y_tr[unl]).mean(), 3))
print("  label propagation, test accuracy:        ", round(lp.score(X_te, y_te), 3))
```

Output:

```text
two moons, 6 labels out of 400 points
  nearest labelled point:             0.858
  label propagation,  3 neighbours:   0.595
  label propagation,  7 neighbours:   0.98
  label propagation, 15 neighbours:   0.985
  label propagation, 60 neighbours:   0.908
digits, 40 labels out of 1257
  1-NN on the 40 labels, test accuracy:     0.852
  propagated labels on unlabelled rows:     0.938
  label propagation, test accuracy:         0.928
```

## Quick questions

### Interview questions

**Q1. What is the cluster assumption?**
Points connected by a dense path of data probably share a label; class boundaries lie in low-density gaps.

**Q2. Why does a small k hurt?**
The graph splits into disconnected pieces; pieces with no labelled point never receive a label (or receive an arbitrary one).

**Q3. What is the difference between label propagation and label spreading?**
Propagation keeps the given labels fixed. Spreading lets them change a little (controlled by alpha), which tolerates noisy labels.

### Check yourself

**1.** In label propagation, an unlabelled node becomes...
(a) the label of the farthest node (b) the average label of its neighbours (c) a random label (d) the majority class overall

**2.** Label propagation works best when...
(a) classes overlap everywhere (b) classes are separated by low-density gaps (c) there are no unlabelled points (d) features are categorical text

**3.** Too many neighbours (large k) can...
(a) disconnect the graph (b) create edges between different classes (c) remove the labels (d) speed up training

<details>
<summary><b>Answers</b></summary>

1. **(b) the average label of its neighbours.** Labels flow along the edges.
2. **(b) classes are separated by low-density gaps.** That is the cluster assumption.
3. **(b) create edges between different classes.** Labels then leak across classes.

</details>

---

Previous: [Self-Training and Pseudo-Labelling](../01_Self_Training_and_Pseudo_Labelling/README.md) · Next: [Contrastive Learning (SimCLR and MoCo)](../03_Contrastive_Learning/README.md)
