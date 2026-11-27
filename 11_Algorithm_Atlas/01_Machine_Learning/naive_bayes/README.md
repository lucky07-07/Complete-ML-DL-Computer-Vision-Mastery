# Naive Bayes

**Picks the class with the highest probability, using Bayes' rule and assuming the features are independent.**

<!-- visual: naive-bayes -->

| Type | Input → output | Learns |
|---|---|---|
| Supervised · classification | features → class probabilities | class priors + one simple distribution per feature per class |

## How it works

1. Prior: how common each class is in the training data.
2. Likelihood: for each feature, how typical its value is within each class.
3. Multiply prior × all the likelihoods (in practice: add their logs).
4. Pick the class with the largest result; normalise to get probabilities.

$$
P(c \mid x_1,\dots,x_n) \propto P(c)\,\textstyle\prod_i P(x_i \mid c)
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Text classification (spam, topics) with word counts | Features strongly depend on each other |
| Very fast training, tiny data, many features | You need well-calibrated probabilities |

## Try it

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
model = GaussianNB().fit(X_tr, y_tr)
print("test accuracy:", round(model.score(X_te, y_te), 3))
print("class priors:", model.class_prior_.round(3))
```

```text
test accuracy: 0.937
class priors: [0.373 0.627]
```

## Watch out

- Multiplying many small probabilities underflows to 0: use log-probabilities.
- A word never seen in a class gives probability 0: use smoothing.

**Maths behind it:** [lesson](../../../00_Mathematics/01_Algebra/04_Exponents_and_Logarithms/README.md)

**Related:** [Logistic Regression](../logistic_regression/README.md) · [k-Nearest Neighbours (k-NN)](../knn/README.md)

[All algorithms](../../README.md)
