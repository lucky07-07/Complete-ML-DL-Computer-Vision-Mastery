# DBSCAN

> **Time:** about 14 minutes · **Notebook:** [open the notebook](03_dbscan.ipynb)

## Meaning

**DBSCAN** (density-based spatial clustering of applications with noise) says: a cluster is a region where points are **packed closely together**. A point with at least **minPts** neighbours within a radius **eps** is a **core point**. Clusters grow outward from core points. Points in sparse areas that no cluster reaches are labelled **noise**.

## Why we need it

- Finds clusters of any shape (moons, rings, snakes).
- Does not need the number of clusters.
- Labels outliers as noise instead of forcing them into a group.

## How it works

1. For every point, count the neighbours within distance eps.
2. Points with at least minPts neighbours are **core** points.
3. Start from an unvisited core point and add every point within eps; keep spreading from any new core points.
4. Non-core points reached this way are **border** points.
5. Points never reached are **noise**.

## Architecture

<!-- visual: ml-dbscan -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/04_Unsupervised_Learning/03_DBSCAN/) to play, pause, step and change the settings.

**Try this:** with the default settings DBSCAN finds the two moons and leaves the scattered points as noise (red crosses). Lower *eps* to 0.040: the moons break into many small clusters and noise explodes. Raise it to 0.150: everything becomes one cluster.

## Input → output

| Input | Output |
|---|---|
| Unlabelled points, eps and minPts | A cluster label for each point, or −1 for noise |

## Formula

$$
N_\varepsilon(p) = \{q : d(p,q) \le \varepsilon\}, \qquad p \text{ is core} \iff |N_\varepsilon(p)| \ge \text{minPts}
$$

- $\varepsilon$: eps: the neighbourhood radius
- $N_\varepsilon(p)$: the points within eps of p (including p)
- $\text{minPts}$: neighbours needed to be a core point

## When to use it

- Irregular shapes and noisy data (GPS points, sensor readings).
- When you do not know how many clusters there are.
- Not when clusters have very different densities (one eps cannot fit all); try HDBSCAN then.

## Example

A delivery company runs DBSCAN on GPS stop locations. Dense groups become customer areas of any shape, and isolated stops are flagged as noise for checking.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Any cluster shape | Sensitive to eps and minPts |
| Finds noise and outliers | Struggles with varying densities |
| No k to choose | Distances lose meaning in very high dimensions |

## Common mistakes

- Not scaling features before choosing eps.
- Guessing eps; use a k-distance plot (sorted distance to the k-th neighbour) and pick the elbow.
- Treating noise points as a real cluster.

## Python implementation

```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

X, truth = make_moons(400, noise=0.07, random_state=0)
rng = np.random.default_rng(0)
X = np.vstack([X, rng.uniform([-1.5, -1], [2.5, 1.5], (20, 2))])
truth = np.append(truth, [-1] * 20)

km = KMeans(2, n_init=10, random_state=0).fit_predict(X)
print("k-means agreement with the moons (ARI):", round(adjusted_rand_score(truth, km), 3))

for eps in [0.05, 0.15, 0.5]:
    lab = DBSCAN(eps=eps, min_samples=5).fit_predict(X)
    print(f"DBSCAN eps={eps:<4}  clusters {len(set(lab) - {-1})}  noise {np.sum(lab == -1):3d}  ARI {adjusted_rand_score(truth, lab):.3f}")

# Choosing eps: distance to the 5th nearest neighbour, sorted
d = np.sort(NearestNeighbors(n_neighbors=5).fit(X).kneighbors(X)[0][:, -1])
print("5th-neighbour distance at the 50th, 90th, 95th, 99th percentile:", np.percentile(d, [50, 90, 95, 99]).round(3))
```

Output:

```text
k-means agreement with the moons (ARI): 0.24
DBSCAN eps=0.05  clusters 21  noise 293  ARI -0.026
DBSCAN eps=0.15  clusters 2  noise  14  ARI 0.961
DBSCAN eps=0.5   clusters 1  noise   4  ARI 0.029
5th-neighbour distance at the 50th, 90th, 95th, 99th percentile: [0.071 0.126 0.161 0.573]
```

## Quick questions

### Interview questions

**Q1. What are core, border and noise points?**
A core point has at least minPts points within eps. A border point is within eps of a core point but is not core itself. Noise points are neither.

**Q2. How do you choose eps?**
Plot each point's distance to its k-th nearest neighbour (k = minPts), sorted; pick eps at the elbow where distances shoot up.

**Q3. When does DBSCAN fail?**
When clusters have very different densities, since one eps cannot suit all of them, and in high dimensions where distances become similar.

### Check yourself

**1.** DBSCAN needs you to choose...
(a) k (b) eps and minPts (c) the number of trees (d) a learning rate

**2.** A point far from all others is labelled...
(a) a core point (b) a border point (c) noise (d) a centroid

**3.** Compared with k-means, DBSCAN is better at...
(a) round clusters only (b) arbitrary shapes and noise (c) very high dimensions (d) huge k

<details>
<summary><b>Answers</b></summary>

1. **(b) eps and minPts.** It never asks for the number of clusters.
2. **(c) noise.** No cluster reaches it.
3. **(b) arbitrary shapes and noise.** Density-based clusters can bend.

</details>

---

Previous: [Hierarchical Clustering](../02_Hierarchical_Clustering/README.md) · Next: [Gaussian Mixture Models](../04_Gaussian_Mixture_Models/README.md)
