# Principal Component Analysis (PCA)

**Finds the directions in which the data spreads most, so you can keep fewer numbers per example.**

<!-- visual: pca -->

| Type | Input → output | Learns |
|---|---|---|
| Unsupervised · dimensionality reduction | n features → fewer features | ordered directions (principal components) |

## How it works

1. Centre the data (subtract the mean of each feature).
2. Find the direction with the most variance: principal component 1.
3. Find the next one, at right angles to the first, and so on.
4. Keep the first few; describe each point by its position along them.

$$
\Sigma = \tfrac{1}{n}X^\top X \qquad \Sigma v_1 = \lambda_1 v_1,\ \ \lambda_1 \text{ largest} \qquad \text{kept share} = \tfrac{\lambda_1 + \dots + \lambda_k}{\sum_j \lambda_j}
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Compress many correlated features | The useful pattern is not in the high-variance directions |
| Plot high-dimensional data in 2-D; speed up other models | You need the original features to stay interpretable |

## Try it

```python
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

X, _ = load_iris(return_X_y=True)
pca = PCA(n_components=4).fit(StandardScaler().fit_transform(X))
print("share of variance per component:", pca.explained_variance_ratio_.round(3))
```

```text
share of variance per component: [0.73  0.229 0.037 0.005]
```

## Watch out

- Standardise first, or the feature with the biggest units dominates.
- Components are mixtures of features, not original features.

**Related:** [K-Means Clustering](../k_means/README.md) · [Linear Regression](../linear_regression/README.md)

[All algorithms](../../README.md)
