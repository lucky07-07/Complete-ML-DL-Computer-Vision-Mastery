# Logistic Regression

> **Time:** about 16 minutes · **Notebook:** [open the notebook](03_logistic_regression.ipynb)

## Meaning

**Logistic regression** is a classifier. It computes a linear score $z = w \cdot x + b$, then passes it through the **sigmoid** function, which squashes any number into a probability between 0 and 1. If the probability is above a **threshold** (usually 0.5), it predicts "yes".

## Why we need it

- It gives probabilities, not just yes/no, so you can rank cases and pick thresholds.
- It is fast, stable and explainable: each weight raises or lowers the odds.
- It is the standard baseline for any binary classification problem.

## How it works

1. Compute the score $z = w \cdot x + b$ (a straight-line formula).
2. Turn it into a probability $p = \sigma(z) = 1/(1+e^{-z})$.
3. Compare with the threshold: $p \ge 0.5$ means class 1.
4. Training adjusts $w, b$ to minimise **log loss**, which punishes confident wrong answers.
5. The boundary where $p = 0.5$ is a straight line ($z = 0$).

## Architecture

<!-- visual: ml-logistic-regression -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/02_Supervised_Learning/03_Logistic_Regression/) to play, pause, step and change the settings.

**Try this:** hover anywhere to see its score z and probability p. The background colour is the probability. Move the *decision threshold*: the boundary line shifts but the probabilities stay the same. Increase *class overlap* and the probabilities near the middle become less certain.

## Input → output

| Input | Output |
|---|---|
| Features of one example | Probability of class 1, and a yes/no decision |

## Formula

$$
p = \sigma(w \cdot x + b) = \frac{1}{1 + e^{-(w\cdot x+b)}}, \qquad \text{LogLoss} = -\frac{1}{n}\sum \big[y\log p + (1-y)\log(1-p)\big]
$$

- $z = w\cdot x+b$: the linear score (log-odds)
- $\sigma$: the sigmoid squashing function
- $p$: predicted probability of class 1
- $y$: true class, 0 or 1

## When to use it

- Binary classification where a straight boundary is good enough.
- You need calibrated probabilities or explainable weights (medicine, credit).
- For more classes, use the softmax version (multinomial logistic regression).

## Example

On the breast cancer dataset, logistic regression on 30 scaled measurements gets about 99% test accuracy and gives each biopsy a probability, so doctors can review borderline cases first.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Outputs probabilities | Only straight decision boundaries (without feature engineering) |
| Fast and explainable | Needs scaled features for good training |
| Works well with many features when regularised | Struggles when classes are perfectly separable without regularisation |

## Common mistakes

- Calling it a regression model: it is used for classification.
- Always using threshold 0.5 even when missing a positive is much worse than a false alarm.
- Forgetting to scale features, which slows or breaks training.

## Python implementation

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, log_loss

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y   # 1 = malignant
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)

p = model.predict_proba(X_te)[:, 1]
print("first five probabilities of malignant:", p[:5].round(3))
print("test accuracy:", round(accuracy_score(y_te, p >= 0.5), 3), " log loss:", round(log_loss(y_te, p), 3))

# The sigmoid by hand matches predict_proba
lr = model[-1]; z = model[0].transform(X_te[:3]) @ lr.coef_[0] + lr.intercept_[0]
print("z:", z.round(2), " sigmoid(z):", (1 / (1 + np.exp(-z))).round(3))

# Lower threshold = catch more cancers, at the cost of more false alarms
for t in [0.5, 0.3, 0.1]:
    pred = (p >= t).astype(int)
    print(f"threshold {t}: recall {recall_score(y_te, pred):.3f}  false alarms {((pred == 1) & (y_te == 0)).sum()}")
```

Output:

```text
first five probabilities of malignant: [1.    0.016 0.026 0.009 0.248]
test accuracy: 0.986  log loss: 0.076
z: [ 9.42 -4.11 -3.61]  sigmoid(z): [1.    0.016 0.026]
threshold 0.5: recall 0.962  false alarms 0
threshold 0.3: recall 0.962  false alarms 6
threshold 0.1: recall 1.000  false alarms 11
```

## Quick questions

### Interview questions

**Q1. Why use the sigmoid?**
It maps any score to a number between 0 and 1 that can be read as a probability, and it is smooth, so the model can be trained with gradients.

**Q2. Why log loss and not squared error?**
Log loss heavily punishes confident wrong answers and gives a convex loss for logistic regression, so training finds the global best weights.

**Q3. Is the decision boundary of logistic regression linear?**
Yes: p = 0.5 exactly where w·x + b = 0, which is a straight line (or flat plane). Curved boundaries need extra features.

### Check yourself

**1.** The sigmoid of 0 is...
(a) 0 (b) 0.5 (c) 1 (d) e

**2.** Lowering the threshold from 0.5 to 0.2 usually...
(a) raises recall (b) lowers recall (c) changes the weights (d) changes the probabilities

**3.** Logistic regression is mainly used for...
(a) predicting prices (b) binary classification (c) clustering (d) dimensionality reduction

<details>
<summary><b>Answers</b></summary>

1. **(b) 0.5.** 1/(1+e⁰) = 1/2.
2. **(a) raises recall.** More cases are called positive, so fewer positives are missed.
3. **(b) binary classification.** Despite its name, it classifies.

</details>

---

Previous: [Multiple and Polynomial Regression](../02_Multiple_and_Polynomial_Regression/README.md) · Next: [K-Nearest Neighbours (k-NN)](../04_K_Nearest_Neighbours/README.md)
