# k-Nearest Neighbours (k-NN)

**Predicts by asking the k most similar training examples and taking their majority vote.**

<!-- visual: knn -->

| Type | Input → output | Learns |
|---|---|---|
| Supervised · classification or regression | features → class (vote) or number (average) | nothing: it stores the training data |

## How it works

1. Store all training examples.
2. For a new point, measure its distance to every stored example.
3. Take the k closest.
4. Classification: majority vote. Regression: average of their values.

$$
d(\mathbf{p}, \mathbf{q}) = \sqrt{\textstyle\sum_i (p_i - q_i)^2} \qquad \hat{y} = \text{majority}\{y_j : j \in \text{k nearest}\}
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Small datasets with few features | Many features (distances stop being meaningful) |
| You want a no-training baseline that is easy to explain | Huge datasets (every prediction scans all of them) |

## Try it

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)          # 13 features on very different scales
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
raw = KNeighborsClassifier(n_neighbors=5).fit(X_tr, y_tr)
scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).fit(X_tr, y_tr)
print("k = 5, raw features:    test accuracy", round(raw.score(X_te, y_te), 3))
print("k = 5, scaled features: test accuracy", round(scaled.score(X_te, y_te), 3))
```

```text
k = 5, raw features:    test accuracy 0.733
k = 5, scaled features: test accuracy 0.978
```

## Watch out

- Scale the features first, or the feature with the biggest units decides everything.
- Small k overfits (jagged map); large k underfits (too smooth).

**Maths behind it:** [lesson](../../../00_Mathematics/01_Algebra/03_Graphs_and_Coordinates/README.md)

**Related:** [K-Means Clustering](../k_means/README.md) · [Naive Bayes](../naive_bayes/README.md)

[All algorithms](../../README.md)
