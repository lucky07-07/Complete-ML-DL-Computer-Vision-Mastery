# Gradient Boosting

> **Time:** about 17 minutes · **Notebook:** [open the notebook](03_gradient_boosting.ipynb)

## Meaning

**Gradient boosting** builds a model as a sum of small trees. It starts with a simple guess (the average). Then each new tree is trained to predict the **residuals**, the errors that are still left, and a small fraction of it (the **learning rate**) is added to the model. Step by step, the errors shrink. It is called *gradient* boosting because the residuals are the negative gradient of the squared-error loss, so each tree is a small step of gradient descent.

## Why we need it

- It is the most accurate family of models for most tabular (spreadsheet-like) data.
- Works with any differentiable loss: squared error, log loss, ranking losses.
- Small learning rate + many trees gives smooth, strong fits.

## How it works

1. Start with a constant prediction: the mean of y.
2. Compute the residuals $r_i = y_i - F(x_i)$.
3. Fit a small regression tree to the residuals.
4. Update $F(x) \leftarrow F(x) + \eta \cdot \text{tree}(x)$, where $\eta$ is the learning rate.
5. Repeat; stop when validation error stops improving.

## Architecture

<!-- visual: ml-gradient-boosting -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/03_Ensemble_Learning/03_Gradient_Boosting/) to play, pause, step and change the settings.

**Try this:** in the lower panel the red sticks are the residuals and the orange steps are the next tree, trained on them. Each round the purple model in the top panel moves a little towards the data. Set the *learning rate* to 1.00: training error falls fastest, but the test error ends higher than with 0.30. Smaller steps generalise better.

## Input → output

| Input | Output |
|---|---|
| Features and a target (numbers or classes) | A sum of many small trees; a prediction |

## Formula

$$
F_0(x) = \bar y, \qquad F_m(x) = F_{m-1}(x) + \eta\, h_m(x), \quad h_m \approx \arg\min_h \sum_i \big(r_{im} - h(x_i)\big)^2, \quad r_{im} = -\frac{\partial L(y_i, F)}{\partial F}\Big|_{F_{m-1}}
$$

- $F_m$: the model after m trees
- $h_m$: tree number m, fitted to the residuals
- $\eta$: learning rate (shrinkage)
- $r_{im}$: residual of example i: the negative gradient of the loss

## When to use it

- Tabular data of almost any size: the default choice in industry and competitions.
- When you can afford some tuning (learning rate, number of trees, depth).
- Less suited to images, audio and text, where neural networks win.

## Example

Predicting diabetes progression from ten health measurements: gradient boosting with 300 shallow trees and learning rate 0.05 gives a better test R² than a single tree, and the staged test error shows where adding trees stops helping.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Top accuracy on tabular data | Sequential: slower to train than a forest |
| Flexible loss functions | Several settings to tune |
| Handles mixed feature types and non-linear effects | Can overfit with too many trees or a high learning rate |

## Common mistakes

- Using a high learning rate and many trees without early stopping.
- Tuning the number of trees on the test set.
- Using deep trees by default; depth 3 to 6 is usually enough.

## Python implementation

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
import numpy as np

X, y = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
print("one tree (depth 3) test R^2:", round(r2_score(y_te, DecisionTreeRegressor(max_depth=3, random_state=0).fit(X_tr, y_tr).predict(X_te)), 3))

gb = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=2, random_state=0).fit(X_tr, y_tr)
test_r2 = [r2_score(y_te, p) for p in gb.staged_predict(X_te)]
for n in (1, 10, 50, 100, 300):
    print(f"gradient boosting with {n:3d} trees: test R^2 {test_r2[n - 1]:.3f}")
print("best number of trees on this split:", int(np.argmax(test_r2)) + 1)

# Boosting by hand: start at the mean, then fit trees to the residuals
F = np.full(len(y_tr), y_tr.mean())
for m in range(3):
    residual = y_tr - F
    tree = DecisionTreeRegressor(max_depth=2).fit(X_tr, residual)
    F += 0.5 * tree.predict(X_tr)
    print(f"after tree {m + 1}: training MSE {((y_tr - F) ** 2).mean():.1f}")
```

Output:

```text
one tree (depth 3) test R^2: 0.188
gradient boosting with   1 trees: test R^2 0.042
gradient boosting with  10 trees: test R^2 0.258
gradient boosting with  50 trees: test R^2 0.372
gradient boosting with 100 trees: test R^2 0.370
gradient boosting with 300 trees: test R^2 0.307
best number of trees on this split: 42
after tree 1: training MSE 3991.3
after tree 2: training MSE 3180.2
after tree 3: training MSE 2758.2
```

## Quick questions

### Interview questions

**Q1. Why is it called gradient boosting?**
For a general loss, each tree is fitted to the negative gradient of the loss with respect to the current predictions. For squared error, that gradient is simply the residual, so the method is gradient descent in the space of functions.

**Q2. What does the learning rate do in gradient boosting?**
It scales each tree's contribution. Smaller values need more trees but usually generalise better; it is the main defence against overfitting together with early stopping.

**Q3. How is gradient boosting different from a random forest?**
A forest grows deep trees independently and averages them (reducing variance). Boosting grows shallow trees in sequence, each correcting the current model (reducing bias).

### Check yourself

**1.** In gradient boosting with squared error, each new tree is trained on...
(a) the original labels (b) the residuals (c) random noise (d) the test set

**2.** A typical gradient boosting tree is...
(a) very deep (b) shallow (depth 2 to 6) (c) a single leaf (d) a linear model

**3.** Lowering the learning rate usually requires...
(a) fewer trees (b) more trees (c) no validation (d) deeper trees only

<details>
<summary><b>Answers</b></summary>

1. **(b) the residuals.** Residuals are the negative gradient of squared error.
2. **(b) shallow (depth 2 to 6).** Many shallow trees, added slowly.
3. **(b) more trees.** Smaller steps need more of them.

</details>

---

Previous: [AdaBoost](../02_AdaBoost/README.md) · Next: [XGBoost, LightGBM and CatBoost](../04_XGBoost_LightGBM_CatBoost/README.md)
