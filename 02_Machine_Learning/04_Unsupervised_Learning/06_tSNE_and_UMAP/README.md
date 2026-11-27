# t-SNE and UMAP

> **Time:** about 15 minutes · **Notebook:** [open the notebook](06_tsne_and_umap.ipynb) · **Helpful background (optional):** [PCA](../05_PCA/README.md)

## Meaning

**t-SNE** (t-distributed stochastic neighbour embedding) and **UMAP** (uniform manifold approximation and projection) turn high-dimensional data into a 2-D or 3-D **map** for looking at. Their goal is different from PCA: they try to keep **neighbours next to neighbours**, even if the overall shape gets bent. Similar examples end up in tight islands, which makes hidden groups easy to see.

## Why we need it

- PCA's flat projection can hide groups that live on curved surfaces.
- They give the most readable pictures of complex data: images, text embeddings, single cells.
- A quick way to check if your features separate the classes at all.

## How it works

1. In the original space, compute for each point which others are its neighbours, as probabilities P (perplexity sets how many neighbours count).
2. Place the points randomly in 2-D.
3. Compute the same neighbour probabilities Q in 2-D, using a heavy-tailed (Student t) curve.
4. Move the points to make Q match P (minimise the KL divergence): neighbours pull together, others push apart.
5. UMAP does something similar with a fuzzy neighbour graph and is much faster on large data.

## Architecture

<!-- visual: ml-tsne -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/04_Unsupervised_Learning/06_tSNE_and_UMAP/) to play, pause, step and change the settings.

**Try this:** on the left, the straight PCA view; on the right, t-SNE starting from a tiny random cloud. Watch the islands form while the KL divergence falls. Change the *perplexity* (3 vs 30): the same data gives a different-looking map. Island positions and sizes are not meaningful; only who is next to whom is.

## Input → output

| Input | Output |
|---|---|
| High-dimensional points | 2-D (or 3-D) coordinates for plotting |

## Formula

$$
p_{j\mid i} \propto e^{-\lVert x_i - x_j\rVert^2 / 2\sigma_i^2}, \qquad q_{ij} \propto \big(1 + \lVert y_i - y_j\rVert^2\big)^{-1}, \qquad \text{KL}(P\,\|\,Q) = \sum_{i\ne j} p_{ij}\log\frac{p_{ij}}{q_{ij}}
$$

- $x_i$: point i in the original space
- $y_i$: point i on the 2-D map
- $\sigma_i$: neighbourhood width, set by the perplexity
- $p_{ij}, q_{ij}$: neighbour probabilities in the original space and on the map

## When to use it

- Visual exploration of embeddings, images or gene data.
- Not as input features for a model, and not to measure distances between clusters.
- Use UMAP (`pip install umap-learn`) when you have hundreds of thousands of points.

## Example

Running t-SNE on the 64-pixel handwritten digits shows ten clear islands, one per digit, even though the algorithm never sees the labels. Some 1s and 7s sit close together because they really do look alike.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Reveals clusters PCA misses | Distances between islands and island sizes are not meaningful |
| Beautiful, readable maps | Results change with perplexity and random seed |
| UMAP is fast and keeps more global shape | t-SNE is slow on very large data and cannot map new points easily |

## Common mistakes

- Reading cluster sizes or gaps as real quantities.
- Running it once and trusting one picture; try several perplexities and seeds.
- Using the 2-D coordinates as features for a classifier.

## Python implementation

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

X, y = load_digits(return_X_y=True)
X_pca = PCA(2, random_state=0).fit_transform(X)
X_tsne = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X)

# How well do the 2-D maps keep similar digits together?
# (k-NN accuracy on the 2-D coordinates; labels were NOT used to make the maps)
for name, Z in [("PCA", X_pca), ("t-SNE", X_tsne)]:
    acc = cross_val_score(KNeighborsClassifier(5), Z, y, cv=5).mean()
    print(f"{name:6} 2-D map: same-digit neighbours (5-NN accuracy) {acc:.3f}")

# Different perplexities give different maps of the same data
for perp in [5, 50]:
    Z = TSNE(2, perplexity=perp, init="pca", random_state=0).fit_transform(X)
    print(f"perplexity {perp:2d}: map spans x {np.ptp(Z[:, 0]):.0f}, y {np.ptp(Z[:, 1]):.0f}")
```

Output:

```text
PCA    2-D map: same-digit neighbours (5-NN accuracy) 0.603
t-SNE  2-D map: same-digit neighbours (5-NN accuracy) 0.976
perplexity  5: map spans x 179, y 179
perplexity 50: map spans x 74, y 92
```

## Quick questions

### Interview questions

**Q1. Why shouldn't you interpret distances between t-SNE clusters?**
t-SNE only tries to preserve local neighbourhoods. The heavy-tailed map distribution pushes groups apart by arbitrary amounts, so gaps and cluster sizes do not reflect real distances or densities.

**Q2. What does perplexity control?**
Roughly the number of effective neighbours each point considers. Low values focus on very local structure; high values consider broader structure.

**Q3. When would you choose UMAP over t-SNE?**
For large datasets (it is much faster), when you want to embed new points later, or when you want a bit more of the global layout preserved.

### Check yourself

**1.** t-SNE mainly preserves...
(a) global distances (b) local neighbourhoods (c) the class labels (d) feature scales

**2.** Is t-SNE a good way to create features for a classifier?
(a) yes, always (b) no, it is mainly for visualisation (c) only with labels (d) only for text

**3.** Compared with PCA, t-SNE is...
(a) linear (b) non-linear (c) exactly the same (d) supervised

<details>
<summary><b>Answers</b></summary>

1. **(b) local neighbourhoods.** Neighbours stay neighbours.
2. **(b) no, it is mainly for visualisation.** Its coordinates are unstable and it cannot map new points directly.
3. **(b) non-linear.** It can unfold curved structure.

</details>

---

Previous: [Principal Component Analysis (PCA)](../05_PCA/README.md) · Next: [Anomaly Detection with Isolation Forest](../07_Anomaly_Detection/README.md)
