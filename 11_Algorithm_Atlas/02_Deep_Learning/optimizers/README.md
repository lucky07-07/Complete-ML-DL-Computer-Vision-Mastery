# Optimizers: SGD, Momentum, Adam

**The rule that turns a gradient into a weight update. Same gradient, different paths downhill.**

<!-- visual: optimizers -->

| Type | Input → output | Learns |
|---|---|---|
| Training technique | gradient → weight update | nothing itself; keeps running averages (Momentum, Adam) |

## How it works

1. SGD: step against the gradient, scaled by the learning rate.
2. Momentum: keep a velocity that adds up past gradients, so steady directions speed up.
3. Adam: momentum plus dividing each coordinate by its recent gradient size.
4. Pick the learning rate first; it matters more than which optimizer.

$$
\text{SGD: } w \leftarrow w - \eta g \quad \text{Momentum: } v \leftarrow 0.9v + g,\ w \leftarrow w - \eta v \quad \text{Adam: } w \leftarrow w - \eta\,\frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Adam: a safe default for most deep networks | Copying a learning rate from another optimizer (Adam's scale is different) |
| SGD + momentum: often the best final accuracy on images, with tuning | Judging an optimizer at one learning rate only |

## Try it

```python
import torch

def race(make_opt, steps=59):
    w = torch.tensor([-5.0, 1.2], requires_grad=True)          # same start as the visual
    opt = make_opt([w])
    for _ in range(steps):
        loss = 0.5 * (w[0] ** 2 + 10 * w[1] ** 2)              # long, narrow valley
        opt.zero_grad(); loss.backward(); opt.step()
    return (0.5 * (w[0] ** 2 + 10 * w[1] ** 2)).item()

lr = 0.05
print("SGD      ", round(race(lambda p: torch.optim.SGD(p, lr=lr)), 4))
print("Momentum ", round(race(lambda p: torch.optim.SGD(p, lr=lr, momentum=0.9)), 4))
print("Adam     ", round(race(lambda p: torch.optim.Adam(p, lr=lr)), 4))
```

```text
SGD       0.0294
Momentum  0.0347
Adam      2.7404
```

## Watch out

- The numbers above match the visual at lr = 0.05, step 59.
- Which one wins changes with the learning rate: try 0.01, 0.1 and 0.2 in the visual.

**Related:** [Neural Network (MLP) and Backpropagation](../neural_network/README.md) · [Linear Regression](../../01_Machine_Learning/linear_regression/README.md)

[All algorithms](../../README.md)
