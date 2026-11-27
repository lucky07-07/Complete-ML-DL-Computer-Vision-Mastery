# AdaBoost

> **Time:** about 15 minutes · **Notebook:** [open the notebook](02_adaboost.ipynb)

## Meaning

**Boosting** builds models **one after another**, each trying to fix the errors of the ones before. **AdaBoost** (adaptive boosting) uses very simple models, usually **stumps** (one-question trees). After each round it increases the **weight** of the examples that were misclassified, so the next stump pays more attention to them. The final prediction is a weighted vote, where more accurate stumps get bigger votes.

## Why we need it

- Turns many weak learners (barely better than guessing) into a strong one.
- It was the first practical boosting method and explains the idea behind all modern boosting.
- Works well on clean data with simple base models.

## How it works

1. Give every training example the same weight.
2. Train a stump that minimises the **weighted** error $e$.
3. Give the stump a vote size $\alpha = \tfrac12 \ln\frac{1-e}{e}$.
4. Increase the weights of the misclassified examples, decrease the others, and normalise.
5. Repeat; the final model is the sign of the weighted sum of all stumps.

## Architecture

<!-- visual: ml-adaboost -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/03_Ensemble_Learning/02_AdaBoost/) to play, pause, step and change the settings.

**Try this:** watch the dot sizes: points that the current stump gets wrong (red rings) grow before the next round. The list on the right shows each stump's question and its vote size α. The background map is the weighted vote so far: straight cuts add up to a round boundary.

## Input → output

| Input | Output |
|---|---|
| Labelled examples (labels +1 / −1) | A sequence of stumps with vote sizes, and their weighted vote |

## Formula

$$
F(x) = \text{sign}\Big(\sum_{m=1}^{M} \alpha_m h_m(x)\Big), \quad \alpha_m = \tfrac12\ln\frac{1-e_m}{e_m}, \quad w_i \leftarrow w_i\, e^{-\alpha_m y_i h_m(x_i)}
$$

- $h_m$: the stump from round m (outputs +1 or −1)
- $e_m$: its weighted error
- $\alpha_m$: its vote size
- $w_i$: weight of example i

## When to use it

- Clean data with few outliers.
- As a teaching tool for boosting; in practice gradient boosting libraries usually win.
- Avoid with noisy labels: AdaBoost keeps increasing the weight of mislabelled points.

## Example

Face detection in early digital cameras (the Viola-Jones detector) used AdaBoost to combine thousands of very simple light/dark rectangle tests into a fast, accurate face finder.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Simple, with few settings | Sensitive to noisy labels and outliers |
| Strong results from weak learners | Sequential, so harder to parallelise |
| Shows which examples are hard | Usually beaten by gradient boosting |

## Common mistakes

- Using deep trees as base learners, which overfits quickly.
- Running too many rounds on noisy data.
- Forgetting that the learning rate and the number of rounds trade off against each other.

## Python implementation

```python
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier

X, y = make_circles(600, noise=0.1, factor=0.5, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

stump = DecisionTreeClassifier(max_depth=1).fit(X_tr, y_tr)
print("one stump, test accuracy:", round(stump.score(X_te, y_te), 3))

ada = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=200, random_state=0).fit(X_tr, y_tr)
for n, acc in enumerate(ada.staged_score(X_te, y_te), 1):
    if n in (1, 5, 20, 50, 200):
        print(f"AdaBoost with {n:3d} stumps: test accuracy {acc:.3f}")

print("first five vote sizes (alpha):", ada.estimator_weights_[:5].round(2))
print("first five weighted errors:   ", ada.estimator_errors_[:5].round(3))
```

Output:

```text
one stump, test accuracy: 0.606
AdaBoost with   1 stumps: test accuracy 0.606
AdaBoost with   5 stumps: test accuracy 0.867
AdaBoost with  20 stumps: test accuracy 0.967
AdaBoost with  50 stumps: test accuracy 0.967
AdaBoost with 200 stumps: test accuracy 0.967
first five vote sizes (alpha): [0.6  0.44 0.65 0.47 0.77]
first five weighted errors:    [0.355 0.391 0.344 0.384 0.316]
```

## Quick questions

### Interview questions

**Q1. How does AdaBoost decide how much each stump counts?**
By its weighted error: α = ½ ln((1−e)/e). A stump with low error gets a large α; one at 50% error gets α = 0.

**Q2. Why is AdaBoost sensitive to label noise?**
A mislabelled point is misclassified again and again, so its weight keeps growing and later stumps waste effort trying to fit it.

**Q3. What is the difference between bagging and boosting?**
Bagging trains models independently on resampled data and averages them (reduces variance). Boosting trains models in sequence, each correcting the previous ones (mainly reduces bias).

### Check yourself

**1.** After a round, AdaBoost increases the weight of examples that were...
(a) classified correctly (b) misclassified (c) in the test set (d) outliers only

**2.** A stump with weighted error 0.5 gets vote size α equal to...
(a) 1 (b) 0 (c) infinity (d) 0.5

**3.** AdaBoost's usual base learner is...
(a) a deep tree (b) a stump (c) k-NN (d) a neural network

<details>
<summary><b>Answers</b></summary>

1. **(b) misclassified.** So the next learner focuses on them.
2. **(b) 0.** ln(1) = 0: it is no better than a coin flip.
3. **(b) a stump.** A one-split tree: a weak learner.

</details>

---

Previous: [Bagging, Random Forest and Extra Trees](../01_Bagging_and_Random_Forest/README.md) · Next: [Gradient Boosting](../03_Gradient_Boosting/README.md)
