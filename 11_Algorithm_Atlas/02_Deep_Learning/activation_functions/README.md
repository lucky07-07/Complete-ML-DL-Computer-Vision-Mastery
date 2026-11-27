# Activation Functions

**The bend after each weighted sum. Without it, a deep network collapses into one straight line.**

<!-- visual: activations -->

| Type | Input → output | Learns |
|---|---|---|
| Building block | one number → one number | nothing (fixed function) |

## How it works

1. A neuron computes a weighted sum z.
2. The activation bends it: a = f(z).
3. In backprop, the gradient is multiplied by the slope f'(z).
4. Where the slope is near 0 the gradient dies; that is why ReLU-style functions train deep networks better.

$$
\sigma(z)=\tfrac{1}{1+e^{-z}} \quad \tanh(z) \quad \text{ReLU}(z)=\max(0,z) \quad \text{GELU}(z)=z\,\Phi(z)
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| ReLU: default for hidden layers | Sigmoid or tanh in many stacked hidden layers (vanishing gradients) |
| Sigmoid / softmax: output layer probabilities; GELU: transformers | ReLU with a very high learning rate (neurons can die at 0) |

## Try it

```python
import torch

x = torch.tensor([-3.0, -1.0, 0.5, 3.0], requires_grad=True)
for name, f in [("sigmoid", torch.sigmoid), ("tanh", torch.tanh), ("ReLU", torch.relu),
                ("GELU", torch.nn.functional.gelu)]:
    y = f(x)
    (g,) = torch.autograd.grad(y.sum(), x)           # slope at each x
    print(f"{name:8s} f(x) = {[round(v, 3) for v in y.tolist()]}")
    print(f"{'':8s} f'(x) = {[round(v, 3) for v in g.tolist()]}")
```

```text
sigmoid  f(x) = [0.047, 0.269, 0.622, 0.953]
         f'(x) = [0.045, 0.197, 0.235, 0.045]
tanh     f(x) = [-0.995, -0.762, 0.462, 0.995]
         f'(x) = [0.01, 0.42, 0.786, 0.01]
ReLU     f(x) = [0.0, 0.0, 0.5, 3.0]
         f'(x) = [0.0, 0.0, 1.0, 1.0]
GELU     f(x) = [-0.004, -0.159, 0.346, 2.996]
         f'(x) = [-0.012, -0.083, 0.867, 1.012]
```

## Watch out

- Sigmoid's slope is at most 0.25, so it shrinks every gradient it passes.
- ReLU's slope is exactly 0 for negatives; leaky ReLU keeps a small slope.

**Related:** [Neural Network (MLP) and Backpropagation](../neural_network/README.md) · [Recurrent Neural Network (RNN)](../rnn/README.md)

[All algorithms](../../README.md)
