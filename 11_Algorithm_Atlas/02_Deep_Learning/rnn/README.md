# Recurrent Neural Network (RNN)

**Reads a sequence one step at a time, carrying a hidden state as its memory.**

<!-- visual: rnn-memory -->

| Type | Input → output | Learns |
|---|---|---|
| Supervised · sequences | sequence → output per step or one output | input weights, recurrent weights, bias (shared over time) |

## How it works

1. Start with an empty hidden state h.
2. At each step mix the new input with the old h: h = tanh(W·h + U·x + b).
3. Use h to predict (every step, or only at the end).
4. Train with backprop through time: unroll the steps and apply the chain rule.

$$
h_t = \tanh(W h_{t-1} + U x_t + b) \qquad \frac{\partial h_T}{\partial h_1} = \textstyle\prod_{t} W^\top \operatorname{diag}(1 - h_t^2)
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Short sequences (tens of steps) | Long sequences (the gradient vanishes, see above) |
| Learning the idea behind LSTMs and transformers | Fast training on a GPU (steps cannot run in parallel) |

## Try it

```python
import torch
from torch import nn

torch.manual_seed(0)
rnn = nn.RNN(input_size=1, hidden_size=16, batch_first=True)
for length in (5, 20, 50):
    x = torch.zeros(1, length, 1, requires_grad=True)
    out, _ = rnn(x)
    out[0, -1].sum().backward()                   # last output ...
    g = x.grad[0, 0].abs().item()                  # ... how much does the FIRST input matter?
    print(f"sequence length {length:2d}: gradient to first input = {g:.2e}")
```

```text
sequence length  5: gradient to first input = 1.56e-02
sequence length 20: gradient to first input = 1.38e-06
sequence length 50: gradient to first input = 5.16e-14
```

## Watch out

- The gradient back to the first input shrinks by a factor at every step.
- Clip gradients: if the factor is above 1 they can explode instead.

**Related:** [Long Short-Term Memory (LSTM)](../lstm/README.md) · [Transformer and Self-Attention](../transformer/README.md) · [Activation Functions](../activation_functions/README.md)

[All algorithms](../../README.md)
