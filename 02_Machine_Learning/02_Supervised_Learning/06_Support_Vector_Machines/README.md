# Support Vector Machines (SVM)

> **Time:** about 17 minutes · **Notebook:** [open the notebook](06_support_vector_machines.ipynb)

## Meaning

A **support vector machine** separates two classes with the line that leaves the **widest margin**, like the widest street you can draw between two groups of houses. Only the points on the edge of the street, the **support vectors**, decide where it goes. The **C** setting trades a wide street against points that end up on the street or the wrong side. **Kernels** let SVMs draw curved boundaries.

## Why we need it

- A wide margin tends to generalise well to new data.
- The boundary depends on only a few points, so far-away points do not disturb it.
- Kernels handle curved boundaries without building features by hand.

## How it works

1. Look for a line $w \cdot x + b = 0$ with all points at least a margin away from it.
2. Maximise the margin width $2/\lVert w\rVert$.
3. Allow some points inside the street, each paying a penalty scaled by **C**.
4. The points on or inside the margin are the support vectors; the rest do not matter.
5. For curves, replace dot products with a **kernel** (such as RBF), which compares points in a richer space.

## Architecture

<!-- visual: ml-svm -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/02_Supervised_Learning/06_Support_Vector_Machines/) to play, pause, step and change the settings.

**Try this:** move *C*. Small C gives a wide street with many ringed support vectors (points allowed inside). Large C narrows the street to avoid violations. Click on the plot to add an orange point: only a point near the street moves the boundary.

## Input → output

| Input | Output |
|---|---|
| Feature vectors with two class labels | A boundary, the margin, the support vectors, and a class for new points |

## Formula

$$
\min_{w,b}\ \tfrac12\lVert w\rVert^2 + C\sum_i \max\big(0,\ 1 - y_i(w\cdot x_i + b)\big), \qquad y_i \in \{-1,+1\}
$$

- $w, b$: the boundary's direction and offset
- $2/\lVert w\rVert$: the street (margin) width
- $C$: penalty for points inside the street or misclassified
- $\max(0, 1-y\,z)$: hinge loss: zero for points safely outside the street

## When to use it

- Small to medium datasets with many features (text, gene data).
- Clear margins between classes.
- Avoid for hundreds of thousands of rows with an RBF kernel (slow); scale features first.

## Example

On the two-moons toy data, a linear SVM gets about 91% test accuracy because the classes curve around each other; an RBF-kernel SVM gets about 94%.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Strong with many features and little data | Slow on very large datasets |
| Robust to far-away points | No probabilities by default |
| Kernels give flexible boundaries | C and kernel settings need tuning; features must be scaled |

## Common mistakes

- Not scaling features.
- Using a huge C, which overfits by chasing every point.
- Using the RBF kernel without tuning gamma.

## Python implementation

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = make_moons(400, noise=0.2, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

for C in [0.01, 1, 100]:
    m = make_pipeline(StandardScaler(), SVC(kernel="linear", C=C)).fit(X_tr, y_tr)
    print(f"linear SVM, C={C:<5} test accuracy {m.score(X_te, y_te):.3f}  support vectors {m[-1].n_support_.sum()}")

for gamma in [0.1, 1, 30]:
    m = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1, gamma=gamma)).fit(X_tr, y_tr)
    print(f"RBF SVM, gamma={gamma:<4} train {m.score(X_tr, y_tr):.3f}  test {m.score(X_te, y_te):.3f}")
```

Output:

```text
linear SVM, C=0.01  test accuracy 0.908  support vectors 173
linear SVM, C=1     test accuracy 0.908  support vectors 94
linear SVM, C=100   test accuracy 0.908  support vectors 92
RBF SVM, gamma=0.1  train 0.879  test 0.917
RBF SVM, gamma=1    train 0.961  test 0.942
RBF SVM, gamma=30   train 0.993  test 0.933
```

## Quick questions

### Interview questions

**Q1. What are support vectors?**
The training points on or inside the margin. They alone determine the boundary; removing any other point changes nothing.

**Q2. What does C control?**
The trade-off between a wide margin and few violations. Small C allows more violations and a wider, simpler margin; large C fits the training data tightly and can overfit.

**Q3. What is the kernel trick?**
Replacing dot products with a kernel function that equals a dot product in a higher-dimensional feature space, so the SVM finds curved boundaries without building those features explicitly.

### Check yourself

**1.** An SVM chooses the boundary that...
(a) passes through the most points (b) has the widest margin (c) minimises the number of features (d) is vertical

**2.** Increasing C usually makes the margin...
(a) wider (b) narrower (c) unchanged (d) disappear

**3.** Which kernel gives curved boundaries?
(a) linear (b) RBF (c) none (d) identity

<details>
<summary><b>Answers</b></summary>

1. **(b) has the widest margin.** Maximum margin is the core idea.
2. **(b) narrower.** Violations cost more, so the street shrinks to avoid them.
3. **(b) RBF.** The RBF kernel compares points by distance and bends the boundary.

</details>

---

Previous: [Naive Bayes](../05_Naive_Bayes/README.md) · Next: [Decision Trees](../07_Decision_Trees/README.md)
