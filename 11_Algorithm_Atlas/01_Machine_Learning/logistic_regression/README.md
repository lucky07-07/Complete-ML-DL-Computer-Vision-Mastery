# Logistic Regression

**Predicts the probability of a yes/no answer by squashing a weighted sum through the sigmoid.**

<!-- visual: logistic-regression -->

| Type | Input → output | Learns |
|---|---|---|
| Supervised · classification | features → probability of class 1 | one weight per feature + a bias |

## How it works

1. Compute a score: weighted sum of the features.
2. Squash it with the sigmoid into a probability between 0 and 1.
3. Measure the error with log loss (confident mistakes cost a lot).
4. Adjust the weights by gradient descent. Predict class 1 when the probability is above a threshold (usually 0.5).

$$
p = \sigma(w \cdot x + b) = \frac{1}{1 + e^{-(w \cdot x + b)}} \qquad \text{loss} = -[y\ln p + (1-y)\ln(1-p)]
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| You need probabilities, not just labels | The boundary between classes is clearly curved |
| You want a strong, explainable baseline for classification | Features are many times more than examples (use regularisation) |

## Try it

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_tr, y_tr)
print("test accuracy:", round(model.score(X_te, y_te), 3))
print("P(class 1) for the first test case:", round(model.predict_proba(X_te[:1])[0, 1], 3))
```

```text
test accuracy: 0.958
P(class 1) for the first test case: 0.001
```

## Watch out

- Despite the name, it is a classifier.
- The boundary is a straight line (a flat plane in many dimensions).

**Maths behind it:** [lesson](../../../00_Mathematics/01_Algebra/04_Exponents_and_Logarithms/README.md)

**Related:** [Linear Regression](../linear_regression/README.md) · [Support Vector Machine (SVM)](../svm/README.md) · [Naive Bayes](../naive_bayes/README.md)

[All algorithms](../../README.md)
