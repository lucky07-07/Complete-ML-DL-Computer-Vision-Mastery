# Gradient Descent: Batch, Stochastic and Mini-batch

> **Time:** about 16 minutes · **Notebook:** [open the notebook](01_gradient_descent_variants.ipynb)

## Meaning

**Gradient descent** trains a model by repeatedly nudging its weights in the direction that lowers the loss fastest (the negative **gradient**). The **learning rate** sets the step size. The variants differ in how many rows they use to compute each step:

- **Batch** GD: all rows. Accurate, smooth steps, but each step is expensive.
- **Stochastic** GD (SGD): one random row. Very cheap, very noisy steps.
- **Mini-batch** GD: a small batch (say 32 rows). The standard choice for neural networks.

**Momentum** keeps a running average of past steps, like a ball rolling downhill, which smooths the zig-zag and speeds up progress along long valleys.

*Analogy:* walking down a foggy hill. Batch GD surveys the whole hill before each step; SGD asks one random passer-by; mini-batch asks a small group.

## Why we need it

- It is how almost every modern model is trained, from logistic regression to large neural networks.
- The choice of learning rate, batch size and momentum decides whether training converges, how fast, and how well.
- Mini-batches make training on huge datasets possible.

## How it works

1. Start from initial weights w.
2. Pick a batch of rows (all, one, or a mini-batch).
3. Compute the gradient of the loss on that batch.
4. Update: v ← βv − η·gradient; w ← w + v (β = 0 means no momentum).
5. Repeat for many steps (one **epoch** = one pass over all rows).

## Architecture

<!-- visual: ml-gd-variants -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/08_Regularisation_and_Optimisation/01_Gradient_Descent_Variants/) to play, pause, step and change the settings.

**Try this:** all three start at the same corner of the loss landscape for fitting a line. Batch (blue) heads straight down; stochastic (orange) zig-zags; mini-batch (purple) is in between. After 60 steps all three are near the best loss of 0.161 (batch 0.172, mini-batch 0.169, SGD 0.199, still jittering). Raise the learning rate to 0.5: all three blow up. Add momentum 0.5 at learning rate 0.15: batch reaches the minimum.

## Input → output

| Input | Output |
|---|---|
| Training data, a model with weights, a loss, a learning rate and a batch size | Trained weights (and a loss curve over steps) |

## Formula

$$
v_{t+1} = \beta v_t - \eta \, \nabla_w L_B(w_t), \qquad w_{t+1} = w_t + v_{t+1}
$$

- $\eta$: learning rate (step size)
- $\beta$: momentum (0 = plain gradient descent)
- $L_B$: loss averaged over the batch B of rows
- $\nabla_w$: gradient with respect to the weights

## When to use it

- **Batch:** small datasets, or when you want exact, smooth convergence.
- **Mini-batch (32 to 512):** the default for neural networks and large data.
- **SGD (batch size 1):** online learning, where data arrives one example at a time.
- **Adam** and other adaptive methods: deep learning, where each weight gets its own step size.

## Example

The code below fits a linear regression with batch, stochastic and mini-batch gradient descent written in NumPy and prints the loss after each epoch, then compares with scikit-learn's SGDRegressor. Per epoch, batch GD takes 1 step, mini-batch 13 and SGD 400. After 10 epochs, SGD (0.157) and mini-batch (0.161) are close to the best loss of 0.152, while batch GD is still at 0.758: each of its steps is precise, but it has taken only 10 of them. scikit-learn's SGDRegressor, with a shrinking learning rate, lands on the exact slope and intercept.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Works for almost any differentiable model | Learning rate must be tuned (too high diverges, too low crawls) |
| Mini-batches scale to huge data and use GPUs well | Needs scaled features |
| SGD noise can help escape poor regions | Can be slow on badly conditioned (long, narrow) loss valleys |

## Common mistakes

- Not scaling features, which makes the loss valley long and narrow.
- Keeping a large constant learning rate with SGD, so it never settles: use a decaying schedule.
- Judging convergence from one noisy SGD step instead of the epoch loss.

## Python implementation

```python
import numpy as np
from sklearn.linear_model import SGDRegressor

rng = np.random.default_rng(3)
x = rng.uniform(0, 2, 400)
y = 1.5 * x - 1 + rng.normal(0, 0.4, 400)
X = np.c_[x, np.ones_like(x)]                 # columns: slope, intercept
w_exact = np.linalg.lstsq(X, y, rcond=None)[0]
loss = lambda w: np.mean((X @ w - y) ** 2)
print("exact least-squares weights:", w_exact.round(3), " best loss", round(loss(w_exact), 4))

def train(batch, lr, epochs=10):
    w, out = np.array([-1.0, 3.5]), []
    for _ in range(epochs):
        idx = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            b = idx[s:s + batch]
            grad = 2 * X[b].T @ (X[b] @ w - y[b]) / len(b)
            w = w - lr * grad
        out.append(loss(w))
    return w, out

for name, batch, lr in [("batch (400 rows)", 400, 0.3), ("stochastic (1 row)", 1, 0.01), ("mini-batch (32 rows)", 32, 0.1)]:
    w, hist = train(batch, lr)
    print(f"{name:22s} loss per epoch: {np.round(hist[:5], 3)} ... final {hist[-1]:.4f}  weights {w.round(3)}")

sgd = SGDRegressor(learning_rate="invscaling", eta0=0.05, max_iter=50, tol=None, random_state=0).fit(x.reshape(-1, 1), y)
print("scikit-learn SGDRegressor: slope", sgd.coef_.round(3), "intercept", sgd.intercept_.round(3))
```

Output:

```text
exact least-squares weights: [ 1.493 -0.97 ]  best loss 0.1524
batch (400 rows)       loss per epoch: [3.352 2.673 2.248 1.906 1.621] ... final 0.7584  weights [0.153 0.611]
stochastic (1 row)     loss per epoch: [0.526 0.191 0.156 0.153 0.154] ... final 0.1571  weights [ 1.524 -0.934]
mini-batch (32 rows)   loss per epoch: [1.851 0.969 0.528 0.337 0.242] ... final 0.1609  weights [ 1.458 -0.844]
scikit-learn SGDRegressor: slope [1.494] intercept [-0.964]
```

## Quick questions

### Interview questions

**Q1. What happens if the learning rate is too large?**
Steps overshoot the minimum; the loss oscillates or grows without limit (diverges).

**Q2. Why use mini-batches instead of single examples?**
A mini-batch gradient is much less noisy than a single-row one, and it uses vectorised hardware (CPU SIMD, GPUs) efficiently, while still being far cheaper than a full-batch step.

**Q3. What does momentum do?**
It accumulates past gradients, so consistent directions build up speed and oscillating directions cancel out. This speeds up progress along narrow valleys.

### Check yourself

**1.** One epoch means...
(a) one gradient step (b) one pass over all training rows (c) one mini-batch (d) one model

**2.** Which variant has the noisiest steps?
(a) batch (b) mini-batch (c) stochastic (1 row) (d) all the same

**3.** Feature scaling helps gradient descent because...
(a) it removes noise (b) it makes the loss surface rounder, so steps point more directly at the minimum (c) it reduces the number of rows (d) it changes the labels

<details>
<summary><b>Answers</b></summary>

1. **(b) one pass over all training rows.** With batch size 32 and 3,200 rows, one epoch is 100 steps.
2. **(c) stochastic (1 row).** One row is a very rough estimate of the full gradient.
3. **(b) it makes the loss surface rounder, so steps point more directly at the minimum.** Uneven scales create long, narrow valleys.

</details>

---

Next: [Ridge, Lasso and Elastic Net](../02_Ridge_Lasso_Elastic_Net/README.md)
