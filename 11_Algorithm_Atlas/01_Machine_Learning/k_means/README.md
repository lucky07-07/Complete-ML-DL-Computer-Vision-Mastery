# K-Means Clustering

**Splits unlabelled data into K groups by repeatedly moving K centres to the middle of their points.**

<!-- visual: k-means -->

| Type | Input → output | Learns |
|---|---|---|
| Unsupervised · clustering | features → group number | K centre points |

## How it works

1. Place K centres (k-means++ picks spread-out starting points).
2. Assign every point to its nearest centre.
3. Move each centre to the mean of its points.
4. Repeat until nothing changes.

$$
\text{minimise inertia} = \textstyle\sum_i \lVert x_i - \mu_{c(i)} \rVert^2
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Roughly round, similar-sized groups | Groups are long, curved or very different in size (try DBSCAN or GMM) |
| Fast first look at structure, customer segments, colour quantisation | You do not know K and cannot estimate it |

## Try it

```python
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris

X, _ = load_iris(return_X_y=True)
for k in (2, 3, 4, 5):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    print(f"K = {k}: inertia {km.inertia_:.1f}")
```

```text
K = 2: inertia 152.3
K = 3: inertia 78.9
K = 4: inertia 57.2
K = 5: inertia 46.4
```

## Watch out

- Inertia always drops as K grows: look for the elbow, not the minimum.
- Scale the features; results depend on the starting centres.

**Related:** [k-Nearest Neighbours (k-NN)](../knn/README.md) · [Principal Component Analysis (PCA)](../pca/README.md)

[All algorithms](../../README.md)
