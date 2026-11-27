# Hierarchical Clustering

> **Time:** about 14 minutes · **Notebook:** [open the notebook](02_hierarchical_clustering.ipynb)

## Meaning

**Agglomerative hierarchical clustering** starts with every point as its own cluster and repeatedly **merges the two closest clusters** until only one is left. The history of merges is drawn as a tree called a **dendrogram**. Cutting the dendrogram at some height gives any number of clusters you like, without re-running anything.

## Why we need it

- You do not have to choose the number of clusters in advance.
- The dendrogram shows structure at every scale: groups inside groups.
- Works with any distance measure, including custom ones.

## How it works

1. Compute the distance between every pair of points.
2. Merge the closest pair of clusters.
3. Update the distances using a **linkage** rule: single (closest members), complete (farthest members), average, or Ward (smallest increase in variance).
4. Repeat until one cluster remains, recording the height of each merge.
5. Cut the dendrogram where there is a big vertical gap.

## Architecture

<!-- visual: ml-hierarchical -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/04_Unsupervised_Learning/02_Hierarchical_Clustering/) to play, pause, step and change the settings.

**Try this:** watch merges appear as joints in the dendrogram, each at the height of the merge distance. Switch *linkage* to single and see long, chain-like merges. In the last phase, change *clusters after the cut* and watch the red line move and the colours change.

## Input → output

| Input | Output |
|---|---|
| Unlabelled points, a distance, a linkage rule | A dendrogram, and cluster labels for any cut |

## Formula

$$
d_{\text{single}}(A,B) = \min_{a\in A, b\in B} d(a,b), \quad d_{\text{complete}}(A,B) = \max_{a,b} d(a,b), \quad d_{\text{average}}(A,B) = \frac{1}{|A||B|}\sum_{a,b} d(a,b)
$$

- $A, B$: two clusters
- $d(a,b)$: distance between two points

## When to use it

- Small to medium datasets (it needs all pairwise distances, so roughly n² memory).
- When the hierarchy itself is interesting: species, documents, gene expression.
- Not for hundreds of thousands of points.

## Example

Biologists cluster animals by DNA similarity; the dendrogram becomes a family tree, and cutting it at different heights gives species, genera and families.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| No need to fix k first | Slow and memory-hungry for big n |
| Dendrogram is very informative | Merges can never be undone |
| Any distance or linkage | Single linkage can chain unrelated points together |

## Common mistakes

- Running it on 100,000 points.
- Not scaling features.
- Using Ward linkage with a non-Euclidean distance.

## Python implementation

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from scipy.cluster.hierarchy import linkage, fcluster

X, species = load_iris(return_X_y=True)
Xs = StandardScaler().fit_transform(X)

for link in ["single", "complete", "average", "ward"]:
    labels = AgglomerativeClustering(n_clusters=3, linkage=link).fit_predict(Xs)
    print(f"{link:8} cluster sizes {np.bincount(labels)}  agreement with species (ARI) {adjusted_rand_score(species, labels):.3f}")

# The merge history (dendrogram data) and cutting it at different heights
Z = linkage(Xs, method="ward")
print("last three merges (cluster a, cluster b, height, size):\n", Z[-3:].round(2))
for k in [2, 3, 4]:
    print(f"cut into {k} clusters -> sizes {np.bincount(fcluster(Z, k, criterion='maxclust'))[1:]}")
```

Output:

```text
single   cluster sizes [100   1  49]  agreement with species (ARI) 0.558
complete cluster sizes [77 49 24]  agreement with species (ARI) 0.573
average  cluster sizes [50 97  3]  agreement with species (ARI) 0.562
ward     cluster sizes [71 49 30]  agreement with species (ARI) 0.615
last three merges (cluster a, cluster b, height, size):
 [[290.   293.     8.    71.  ]
 [294.   296.    12.64 101.  ]
 [295.   297.    27.25 150.  ]]
cut into 2 clusters -> sizes [ 49 101]
cut into 3 clusters -> sizes [49 30 71]
cut into 4 clusters -> sizes [49 30 45 26]
```

## Quick questions

### Interview questions

**Q1. What does the height of a joint in a dendrogram mean?**
The distance between the two clusters at the moment they were merged. Long vertical lines mean well-separated groups.

**Q2. Compare single and complete linkage.**
Single linkage uses the closest pair of points, so it can follow chains and find elongated shapes but is sensitive to noise. Complete linkage uses the farthest pair, giving compact, similar-sized clusters.

**Q3. Why is hierarchical clustering slow on big data?**
It needs the distance between all pairs of points (n² of them) and repeated merges, so time and memory grow at least quadratically.

### Check yourself

**1.** Agglomerative clustering starts with...
(a) one big cluster (b) each point as its own cluster (c) k random centres (d) a labelled training set

**2.** To get 3 clusters from a dendrogram you...
(a) re-run with k = 3 (b) cut it where 3 branches cross the line (c) delete leaves (d) average the heights

**3.** Which linkage minimises the increase in within-cluster variance?
(a) single (b) complete (c) average (d) Ward

<details>
<summary><b>Answers</b></summary>

1. **(b) each point as its own cluster.** It merges bottom-up.
2. **(b) cut it where 3 branches cross the line.** One tree gives every possible number of clusters.
3. **(d) Ward.** Ward merges the pair that increases variance the least.

</details>

---

Previous: [K-Means Clustering](../01_K_Means/README.md) · Next: [DBSCAN](../03_DBSCAN/README.md)
