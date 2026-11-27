# Perceptron

**The first neural network: one neuron that draws a straight line and moves it after every mistake.**

<!-- visual: perceptron -->

| Type | Input → output | Learns |
|---|---|---|
| Supervised · binary classification | features → class (yes / no) | one weight per feature + a bias |

## How it works

1. Score a point: weighted sum of its features plus the bias.
2. Predict class 1 if the score is above 0, else class 0.
3. If the prediction is wrong, add the point (times its label ±1) to the weights.
4. Repeat over the data until a whole pass has no mistakes.

$$
\hat{y} = \text{step}(w \cdot x + b) \qquad \text{on a mistake: } w \leftarrow w + y\,x,\ \ b \leftarrow b + y
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Learning how neurons and weight updates work | The classes overlap (it never settles) |
| The classes can be split by a straight line | You need probabilities (use logistic regression) |

## Try it

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
sc = StandardScaler().fit(X_tr)
p = Perceptron(random_state=0).fit(sc.transform(X_tr), y_tr)
print("breast cancer, test accuracy:", round(p.score(sc.transform(X_te), y_te), 3))

X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]); y_xor = np.array([0, 1, 1, 0])
xor = Perceptron(max_iter=1000, random_state=0).fit(X_xor, y_xor)
print("XOR, accuracy on its own 4 points:", xor.score(X_xor, y_xor))
```

```text
breast cancer, test accuracy: 0.965
XOR, accuracy on its own 4 points: 0.5
```

## Watch out

- It can only draw straight lines: it fails on XOR (0.5 above).
- With noisy labels it never stops updating: try 10% flipped labels in the visual.

**Related:** [Neural Network (MLP) and Backpropagation](../neural_network/README.md) · [Activation Functions](../activation_functions/README.md) · [Logistic Regression](../../01_Machine_Learning/logistic_regression/README.md)

[All algorithms](../../README.md)
