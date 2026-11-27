# K-Nearest Neighbours (k-NN)

> **Time:** about 13 minutes · **Notebook:** [open the notebook](04_k_nearest_neighbours.ipynb)

## Meaning

**k-Nearest Neighbours** has no training step. To classify a new point, it finds the **k** training examples closest to it and lets them **vote**: the most common class wins. For regression it averages their values.

*Analogy:* to guess if a new restaurant is good, ask the 5 people who live closest to it.

## Why we need it

- Simple to understand and needs no training.
- Can draw any boundary shape, however curved.
- A good baseline and a useful way to think about similarity.

## How it works

1. Store all training examples.
2. For a new point, compute its distance to every stored example (usually straight-line, Euclidean).
3. Take the k nearest ones.
4. Classification: majority vote. Regression: average.

## Architecture

<!-- visual: ml-knn -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/02_Supervised_Learning/04_K_Nearest_Neighbours/) to play, pause, step and change the settings.

**Try this:** drag the black query point. The circle reaches its k nearest neighbours and the bar shows their vote. Set *k* to 1: the decision map becomes patchy and follows single noisy points (overfitting). Set it large: the map becomes smooth and may miss detail (underfitting).

## Input → output

| Input | Output |
|---|---|
| A new point's features plus the stored training set | The majority class (or average value) of its k nearest neighbours |

## Formula

$$
d(a, b) = \sqrt{\sum_{j=1}^{d}(a_j - b_j)^2}, \qquad \hat y = \text{most common } y \text{ among the } k \text{ nearest}
$$

- $d(a,b)$: Euclidean distance between two points
- $k$: number of neighbours that vote (a hyperparameter)

## When to use it

- Small to medium datasets with few features.
- Irregular class boundaries.
- Avoid with many features (distances become meaningless) or with millions of rows (slow prediction).

## Example

Wine classification: with scaled chemistry measurements, a new wine is assigned the cultivar of the 5 most similar wines in the cellar's records.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| No training time | Slow predictions on big data |
| Any boundary shape | Needs feature scaling |
| Easy to explain with examples | Weak with many features (curse of dimensionality) |

## Common mistakes

- Not scaling features: a feature measured in thousands drowns out one measured in decimals.
- Using an even k for two classes, which allows ties.
- Choosing k by training accuracy (k = 1 always scores 100% there).

## Python implementation

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

raw = KNeighborsClassifier(5).fit(X_tr, y_tr)
scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(X_tr, y_tr)
print("test accuracy without scaling:", round(raw.score(X_te, y_te), 3))
print("test accuracy with scaling:   ", round(scaled.score(X_te, y_te), 3))

# Choosing k with cross-validation
for k in [1, 3, 5, 9, 15, 31]:
    cv = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k)), X_tr, y_tr, cv=5)
    print(f"k = {k:2d}  cross-validated accuracy {cv.mean():.3f}")

# Which neighbours voted for the first test wine?
dist, idx = scaled[-1].kneighbors(scaled[0].transform(X_te[:1]))
print("neighbour classes:", y_tr[idx[0]], " prediction:", scaled.predict(X_te[:1])[0], " true:", y_te[0])
```

Output:

```text
test accuracy without scaling: 0.722
test accuracy with scaling:    0.963
k =  1  cross-validated accuracy 0.920
k =  3  cross-validated accuracy 0.928
k =  5  cross-validated accuracy 0.944
k =  9  cross-validated accuracy 0.952
k = 15  cross-validated accuracy 0.944
k = 31  cross-validated accuracy 0.960
neighbour classes: [0 0 0 0 0]  prediction: 0  true: 0
```

## Quick questions

### Interview questions

**Q1. Why must you scale features for k-NN?**
Distance adds up differences across features. A feature with a large range (like income) dominates one with a small range (like age in decades) unless both are put on the same scale.

**Q2. What does k control?**
Small k follows local detail and noise (low bias, high variance). Large k averages over many points and gives smooth boundaries (high bias, low variance).

**Q3. Why is k-NN called a lazy learner?**
It does no work at training time; it just stores the data and does all the computation when a prediction is requested.

### Check yourself

**1.** k-NN with k = 1 on its own training data gets accuracy...
(a) about 50% (b) 100% (each point is its own neighbour) (c) 0% (d) it cannot be computed

**2.** Which step is essential before k-NN?
(a) one-hot encoding the label (b) feature scaling (c) removing all outliers (d) adding polynomial features

**3.** k-NN is slow at...
(a) training (b) prediction (c) both equally (d) neither

<details>
<summary><b>Answers</b></summary>

1. **(b) 100% (each point is its own neighbour).** That is why training accuracy is useless for choosing k.
2. **(b) feature scaling.** Distances are only fair when features share a scale.
3. **(b) prediction.** It compares each new point with all stored examples.

</details>

---

Previous: [Logistic Regression](../03_Logistic_Regression/README.md) · Next: [Naive Bayes](../05_Naive_Bayes/README.md)
