# Neural Network (MLP) and Backpropagation

**Layers of neurons, each a weighted sum plus a bend, trained by sending the error backwards.**

<!-- visual: neural-network -->

| Type | Input → output | Learns |
|---|---|---|
| Supervised · classification or regression | numbers → numbers (class scores or values) | a weight matrix and bias vector per layer |

## How it works

1. Forward pass: each layer computes weighted sums, then an activation (e.g. ReLU).
2. The last layer gives scores; softmax turns them into probabilities.
3. A loss (cross-entropy) measures how wrong the output is.
4. Backpropagation uses the chain rule to get every weight's gradient; an optimizer updates them. Repeat.

$$
h = \text{ReLU}(W_1x + b_1) \qquad \hat{y} = \text{softmax}(W_2h + b_2) \qquad w \leftarrow w - \eta\,\frac{\partial L}{\partial w}
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Tabular, text or image features with non-linear patterns | Small tabular data (gradient boosting usually wins) |
| You have enough data (thousands of examples or more) | You must explain each decision simply |

## Try it

```python
import torch
from torch import nn

torch.manual_seed(0)
X = torch.tensor([[0., 0], [0, 1], [1, 0], [1, 1]]); y = torch.tensor([0, 1, 1, 0])  # XOR
net = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 2))
opt = torch.optim.Adam(net.parameters(), lr=0.05)
for step in range(300):
    loss = nn.functional.cross_entropy(net(X), y)   # forward pass + loss
    opt.zero_grad(); loss.backward(); opt.step()     # backprop + update
    if step in (0, 299):
        print(f"step {step:3d}  loss {loss.item():.4f}")
print("predictions:", net(X).argmax(1).tolist(), " targets:", y.tolist())
```

```text
step   0  loss 0.6872
step 299  loss 0.0003
predictions: [0, 1, 1, 0]  targets: [0, 1, 1, 0]
```

## Watch out

- One hidden layer is enough to solve XOR, which the perceptron cannot.
- Scale the inputs and start with small random weights, or training stalls.

**Related:** [Perceptron](../perceptron/README.md) · [Activation Functions](../activation_functions/README.md) · [Optimizers: SGD, Momentum, Adam](../optimizers/README.md)

[All algorithms](../../README.md)
