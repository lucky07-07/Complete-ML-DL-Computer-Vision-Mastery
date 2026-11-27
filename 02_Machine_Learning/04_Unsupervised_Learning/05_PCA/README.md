# Principal Component Analysis (PCA)

> **Time:** about 16 minutes · **Notebook:** [open the notebook](05_pca.ipynb) · **Helpful background (optional):** [Phase 0 Mathematics](../../../00_Mathematics/README.md) (vectors and matrices)

## Meaning

**Dimensionality reduction** means describing each example with fewer numbers while keeping as much information as possible. **PCA** finds new axes, called **principal components**, that point in the directions where the data **spreads out the most**. The first component holds the most variance, the second the most of what is left (at a right angle to the first), and so on. Keeping only the first few components gives a smaller, still-informative version of the data.

## Why we need it

- Speeds up models and removes redundant, correlated features.
- Lets you plot high-dimensional data in 2-D.
- Reduces noise and helps with the curse of dimensionality.

## How it works

1. **Centre** the data (subtract each feature's mean); usually also scale it.
2. Compute the **covariance matrix** of the features.
3. Find its **eigenvectors** (the component directions) and **eigenvalues** (the variance along each).
4. Sort by eigenvalue and keep the top k components.
5. Project the data onto them: each example becomes k numbers.

## Architecture

<!-- visual: ml-pca -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/04_Unsupervised_Learning/05_PCA/) to play, pause, step and change the settings.

**Try this:** watch the line spin and the variance meter rise and fall; the dot on the right-hand curve peaks exactly at PC1. Then the points slide onto PC1: two numbers become one. Lower *correlation between the features* to 0: no direction is special and PC1 keeps only about half the spread.

## Input → output

| Input | Output |
|---|---|
| A table with d numeric features | k ≪ d new features (component scores) and the share of variance each keeps |

## Formula

$$
\Sigma = \frac{1}{n} X_c^\top X_c, \qquad \Sigma v_j = \lambda_j v_j, \qquad Z = X_c\,[v_1, \dots, v_k], \qquad \text{explained}_j = \frac{\lambda_j}{\sum_i \lambda_i}
$$

- $X_c$: centred data
- $\Sigma$: covariance matrix
- $v_j, \lambda_j$: j-th eigenvector (direction) and eigenvalue (variance)
- $Z$: the reduced data

## When to use it

- Many correlated numeric features.
- Visualising data, or speeding up a slow model.
- Not when the important structure is curved (use t-SNE or UMAP to visualise), or when you must keep original, interpretable features.

## Example

The handwritten digits dataset has 64 pixel features. PCA keeps 90% of the variance with about 21 components, and a classifier on those 21 numbers is almost as accurate as on all 64.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Fast and exact | Only linear directions |
| Removes correlation | Components are mixtures of features, harder to explain |
| Explained variance tells you what you lose | Sensitive to feature scaling |

## Common mistakes

- Forgetting to scale features with different units.
- Fitting PCA on all data before the train/test split (leakage).
- Assuming the highest-variance direction is the most useful for prediction; it may not be.

## Python implementation

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X, y = load_digits(return_X_y=True)
pca = PCA().fit(X)
cum = np.cumsum(pca.explained_variance_ratio_)
print("features:", X.shape[1])
for p in [0.5, 0.8, 0.9, 0.95]:
    print(f"components needed for {p:.0%} of the variance: {np.argmax(cum >= p) + 1}")

# PCA by hand: eigenvectors of the covariance matrix
Xc = X - X.mean(axis=0)
vals, vecs = np.linalg.eigh(np.cov(Xc, rowvar=False))
print("top 3 eigenvalues by hand:", np.sort(vals)[::-1][:3].round(1))
print("top 3 from sklearn:       ", pca.explained_variance_[:3].round(1))

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
for k in [5, 21, 64]:
    m = make_pipeline(StandardScaler(), PCA(k), LogisticRegression(max_iter=3000)).fit(X_tr, y_tr)
    print(f"logistic regression on {k:2d} components: test accuracy {m.score(X_te, y_te):.3f}")
```

Output:

```text
features: 64
components needed for 50% of the variance: 5
components needed for 80% of the variance: 13
components needed for 90% of the variance: 21
components needed for 95% of the variance: 29
top 3 eigenvalues by hand: [179.  163.7 141.8]
top 3 from sklearn:        [179.  163.7 141.8]
logistic regression on  5 components: test accuracy 0.815
logistic regression on 21 components: test accuracy 0.952
logistic regression on 64 components: test accuracy 0.972
```

## Quick questions

### Interview questions

**Q1. What does the first principal component represent?**
The direction in feature space along which the data varies the most; projecting onto it keeps the largest possible share of the total variance.

**Q2. Why scale features before PCA?**
PCA follows variance. A feature measured in large units has a large variance and would dominate the components purely because of its units.

**Q3. How do you choose the number of components?**
Keep enough to explain a target share of variance (for example 90% or 95%), look for an elbow in the scree plot, or choose by validation score of the downstream model.

### Check yourself

**1.** Principal components are...
(a) the original features (b) eigenvectors of the covariance matrix (c) cluster centres (d) decision boundaries

**2.** PC2 is always ... to PC1.
(a) parallel (b) at a right angle (orthogonal) (c) identical (d) opposite

**3.** PCA can find...
(a) only straight-line (linear) structure (b) any curved structure (c) class labels (d) missing values

<details>
<summary><b>Answers</b></summary>

1. **(b) eigenvectors of the covariance matrix.** Their eigenvalues are the variances along them.
2. **(b) at a right angle (orthogonal).** Components are orthogonal.
3. **(a) only straight-line (linear) structure.** It is a linear method.

</details>

---

Previous: [Gaussian Mixture Models](../04_Gaussian_Mixture_Models/README.md) · Next: [t-SNE and UMAP](../06_tSNE_and_UMAP/README.md)
