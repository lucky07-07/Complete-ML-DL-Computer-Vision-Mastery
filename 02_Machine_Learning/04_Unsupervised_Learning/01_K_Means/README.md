# K-Means Clustering

> **Time:** about 15 minutes · **Notebook:** [open the notebook](01_k_means.ipynb)

## Meaning

**Clustering** groups similar examples together when there are **no labels**. **k-means** finds **k** groups. Each group has a **centre** (centroid). The algorithm repeats two steps: give every point to its nearest centre, then move each centre to the average of its points. It stops when nothing changes.

*Analogy:* placing k ice-cream stalls on a beach. Each person walks to the nearest stall; then each stall moves to the middle of its customers; repeat.

## Why we need it

- Simple, fast and scales to millions of points.
- Useful for customer segments, compressing colours in images, and grouping documents.
- Its centres are easy to describe ("the average customer of group 2").

## How it works

1. Choose k and place k starting centres (k-means++ spreads them out).
2. **Assign:** each point joins its nearest centre.
3. **Update:** move each centre to the mean of its points.
4. Repeat until assignments stop changing.
5. Run several random starts and keep the one with the lowest **inertia**.

## Architecture

<!-- visual: ml-kmeans -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/04_Unsupervised_Learning/01_K_Means/) to play, pause, step and change the settings.

**Try this:** watch the two steps alternate: thin lines show which centre each point belongs to, then the centres slide to the middle of their points, and the inertia curve drops. Change *random start*: some starts get stuck with two centres sharing one group (higher inertia). The elbow chart shows the best inertia for each k; the bend is at k = 4.

## Input → output

| Input | Output |
|---|---|
| Unlabelled points (features only) and a number k | A cluster number for each point, and k centres |

## Formula

$$
\text{inertia} = \sum_{i=1}^{n} \lVert x_i - \mu_{c(i)} \rVert^2, \qquad \mu_j = \frac{1}{|C_j|}\sum_{x_i \in C_j} x_i
$$

- $\mu_j$: centre of cluster j
- $c(i)$: the cluster point i is assigned to
- $C_j$: the set of points in cluster j

## When to use it

- Roughly round, similar-sized groups.
- Large datasets where speed matters.
- Not for odd shapes (moons, rings), very different densities, or lots of outliers: use DBSCAN or a mixture model.

## Example

A shop groups customers by yearly spend and visits per month. k-means with k = 4 finds bargain hunters, occasional big spenders, loyal regulars and new customers; marketing then writes one message per group.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Fast and simple | You must choose k |
| Scales to big data | Assumes round clusters of similar size |
| Centres are easy to interpret | Sensitive to scale, outliers and the starting centres |

## Common mistakes

- Not scaling features, so one large-range feature decides everything.
- Using a single random start.
- Choosing k only by inertia: it always falls as k grows. Use the elbow or the silhouette score.

## Python implementation

```python
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

X, true_groups = make_blobs(n_samples=400, centers=4, cluster_std=1.0, random_state=7)

for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    print(f"k = {k}  inertia {km.inertia_:8.1f}  silhouette {silhouette_score(X, km.labels_):.3f}")

km = KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
print("centres:\n", km.cluster_centers_.round(2))
print("points per cluster:", np.bincount(km.labels_))
print("cluster of a new point (0, 0):", km.predict([[0, 0]])[0])

# Single random starts can get stuck; several restarts (n_init) protect you
single = [KMeans(n_clusters=4, n_init=1, init="random", random_state=s).fit(X).inertia_ for s in range(8)]
print("inertia of 8 single random starts:", [round(v) for v in single])
print("best of 10 starts (n_init=10):    ", round(km.inertia_))
```

Output:

```text
k = 2  inertia  12331.3  silhouette 0.589
k = 3  inertia   3484.1  silhouette 0.764
k = 4  inertia    750.3  silhouette 0.810
k = 5  inertia    676.3  silhouette 0.688
k = 6  inertia    610.3  silhouette 0.568
k = 7  inertia    539.0  silhouette 0.447
centres:
 [[ 0.02 -8.65]
 [-8.55  5.58]
 [ 9.63  0.54]
 [-1.25  4.36]]
points per cluster: [100 100 100 100]
cluster of a new point (0, 0): 3
inertia of 8 single random starts: [750, 3418, 3410, 750, 3418, 3418, 9527, 3414]
best of 10 starts (n_init=10):     750
```

## Quick questions

### Interview questions

**Q1. How do you choose k?**
Try several values and look for the elbow in the inertia curve, compare silhouette scores, or use domain knowledge (for example, the business wants 5 segments).

**Q2. Why does k-means need feature scaling?**
It uses Euclidean distance, so a feature with a large numeric range dominates the distance and therefore the clusters.

**Q3. Does k-means always find the best clustering?**
No. It always converges, but only to a local minimum that depends on the starting centres. k-means++ initialisation and several restarts (n_init) reduce the risk.

### Check yourself

**1.** In the update step, each centre moves to...
(a) a random point (b) the mean of its assigned points (c) the origin (d) the farthest point

**2.** Inertia always gets smaller when...
(a) k grows (b) k shrinks (c) data is scaled (d) outliers are added

**3.** k-means struggles most with...
(a) round clusters (b) two interleaved moon shapes (c) well-separated blobs (d) scaled data

<details>
<summary><b>Answers</b></summary>

1. **(b) the mean of its assigned points.** That minimises the squared distances within the cluster.
2. **(a) k grows.** More centres can only bring points closer; that is why inertia alone cannot choose k.
3. **(b) two interleaved moon shapes.** It assumes compact, roughly round groups.

</details>

---

Next: [Hierarchical Clustering](../02_Hierarchical_Clustering/README.md)
