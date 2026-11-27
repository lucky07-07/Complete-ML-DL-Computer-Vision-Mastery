# Gaussian Mixture Models

> **Time:** about 16 minutes · **Notebook:** [open the notebook](04_gaussian_mixture_models.ipynb)

## Meaning

A **Gaussian mixture model (GMM)** assumes the data comes from a few **bell-shaped blobs** (Gaussians), each with its own centre, shape and size, mixed together. It fits them with the **EM algorithm** and gives each point a **probability** of belonging to each blob (a *soft* assignment), unlike k-means, which gives a hard yes/no.

## Why we need it

- Clusters can be stretched and tilted (ellipses), not just round.
- Soft memberships show uncertainty for points between groups.
- It is a full probability model: it can score how unusual a new point is and even generate new data.

## How it works

1. Start with K blobs (centres, covariance shapes and weights), often from k-means.
2. **E-step:** for every point, compute the probability that each blob produced it.
3. **M-step:** update each blob's centre, shape and weight using those probabilities as weights.
4. Repeat until the **log-likelihood** stops improving.
5. Choose K with BIC or AIC (lower is better).

## Architecture

<!-- visual: ml-gmm -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/04_Unsupervised_Learning/04_Gaussian_Mixture_Models/) to play, pause, step and change the settings.

**Try this:** watch the ellipses start as small circles and stretch to fit the three tilted groups while the log-likelihood rises and then flattens. Hover a point between two groups to read its soft membership. Change *number of components* to 2 or 4 and see how EM shares the data.

## Input → output

| Input | Output |
|---|---|
| Unlabelled points and the number of components K | K Gaussians (means, covariances, weights) and a membership probability for every point |

## Formula

$$
p(x) = \sum_{k=1}^{K} \pi_k\, \mathcal N(x \mid \mu_k, \Sigma_k), \qquad \gamma_{ik} = \frac{\pi_k \mathcal N(x_i\mid \mu_k,\Sigma_k)}{\sum_j \pi_j \mathcal N(x_i\mid\mu_j,\Sigma_j)}
$$

- $\pi_k$: weight of component k (how common it is)
- $\mu_k, \Sigma_k$: centre and covariance (shape) of component k
- $\gamma_{ik}$: responsibility: probability that point i belongs to component k

## When to use it

- Elliptical or overlapping clusters.
- When you need probabilities or a density (for anomaly scores).
- Not for strange non-elliptical shapes, or very high dimensions with little data (covariances become unstable).

## Example

In speaker recognition, each person's voice features were classically modelled as a mixture of Gaussians; a new recording is assigned to the speaker whose mixture gives it the highest likelihood.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Soft, probabilistic clusters | Must choose K |
| Flexible elliptical shapes | EM can get stuck in poor local optima |
| Gives a density for anomaly detection | Covariance estimates need enough data |

## Common mistakes

- Using full covariance with very little data (try 'diag' or 'spherical').
- Running EM only once; use several initialisations.
- Reading soft memberships as certainty about the real-world groups.

## Python implementation

```python
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

X, truth = make_blobs(600, centers=3, random_state=170)
X = X @ np.array([[0.6, -0.64], [-0.4, 0.85]])      # stretch and tilt the blobs

km = KMeans(3, n_init=10, random_state=0).fit_predict(X)
gmm = GaussianMixture(3, covariance_type="full", random_state=0).fit(X)
print("k-means ARI:", round(adjusted_rand_score(truth, km), 3), "  GMM ARI:", round(adjusted_rand_score(truth, gmm.predict(X)), 3))
print("EM iterations:", gmm.n_iter_, " weights:", gmm.weights_.round(2))

# Soft memberships for three points
print("membership probabilities:\n", gmm.predict_proba(X[:3]).round(3))

# Choosing K with BIC (lower is better)
for k in range(1, 6):
    print(f"K = {k}  BIC {GaussianMixture(k, random_state=0).fit(X).bic(X):8.1f}")
```

Output:

```text
k-means ARI: 0.587   GMM ARI: 1.0
EM iterations: 11  weights: [0.33 0.33 0.33]
membership probabilities:
 [[1. 0. 0.]
 [1. 0. 0.]
 [0. 0. 1.]]
K = 1  BIC   4340.7
K = 2  BIC   3577.5
K = 3  BIC   3129.9
K = 4  BIC   3161.6
K = 5  BIC   3188.4
```

## Quick questions

### Interview questions

**Q1. How is a GMM different from k-means?**
k-means gives hard assignments and assumes round clusters of similar size. A GMM gives soft probabilities and lets each cluster have its own elliptical shape, size and weight. k-means is like a GMM with equal, round covariances and hard assignments.

**Q2. What do the E-step and M-step do?**
The E-step computes each point's responsibility for each component given the current parameters. The M-step re-estimates the parameters using those responsibilities as weights.

**Q3. How do you choose the number of components?**
Fit several K and compare an information criterion such as BIC, which rewards fit but penalises extra parameters.

### Check yourself

**1.** A GMM gives each point...
(a) one hard label only (b) a probability for each component (c) a distance to the origin (d) a decision tree path

**2.** EM guarantees that the log-likelihood...
(a) reaches the global maximum (b) never decreases between iterations (c) is always zero (d) decreases

**3.** The covariance matrix controls a component's...
(a) weight (b) shape and orientation (c) number of points (d) learning rate

<details>
<summary><b>Answers</b></summary>

1. **(b) a probability for each component.** That is a soft assignment.
2. **(b) never decreases between iterations.** It only guarantees steady improvement to a local optimum.
3. **(b) shape and orientation.** It stretches and tilts the ellipse.

</details>

---

Previous: [DBSCAN](../03_DBSCAN/README.md) · Next: [Principal Component Analysis (PCA)](../05_PCA/README.md)
