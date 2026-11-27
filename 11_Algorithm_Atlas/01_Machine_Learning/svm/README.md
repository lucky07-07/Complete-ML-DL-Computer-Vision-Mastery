# Support Vector Machine (SVM)

**Separates two classes with the line that leaves the widest possible empty street between them.**

<!-- visual: svm -->

| Type | Input → output | Learns |
|---|---|---|
| Supervised · classification (also regression) | features → class | a boundary defined by a few support vectors |

## How it works

1. Look for a line that separates the classes.
2. Among all such lines, prefer the one with the widest margin (street).
3. Allow some points inside the street, paying a penalty set by C.
4. Kernels (e.g. RBF) let the same idea draw curved boundaries.

$$
\min_{w,b}\ \tfrac{1}{2}\lVert w\rVert^2 + C\textstyle\sum_i \max(0,\ 1 - y_i(w \cdot x_i + b)) \qquad \text{margin} = \tfrac{2}{\lVert w\rVert}
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Medium-sized data with many features (e.g. text) | Hundreds of thousands of rows (kernel SVMs get slow) |
| Clear margin between classes | You need probabilities directly |

## Try it

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
for C in (0.01, 1, 100):
    m = make_pipeline(StandardScaler(), SVC(kernel="linear", C=C)).fit(X_tr, y_tr)
    print(f"C = {C:>6}: test {m.score(X_te, y_te):.3f}  support vectors {m[-1].n_support_.sum()}")
```

```text
C =   0.01: test 0.965  support vectors 97
C =      1: test 0.972  support vectors 35
C =    100: test 0.944  support vectors 25
```

## Watch out

- Always scale features first.
- The visual uses the squared hinge (as scikit-learn's LinearSVC); the formula above is the classic hinge.

**Related:** [Logistic Regression](../logistic_regression/README.md) · [k-Nearest Neighbours (k-NN)](../knn/README.md)

[All algorithms](../../README.md)
