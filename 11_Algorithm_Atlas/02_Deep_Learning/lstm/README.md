# Long Short-Term Memory (LSTM)

**An RNN with a separate memory lane and gates that decide what to forget, write and read.**

<!-- visual: lstm-cell -->

| Type | Input → output | Learns |
|---|---|---|
| Supervised · sequences | sequence → output per step or one output | four sets of weights: forget, input, output gates and candidate |

## How it works

1. Forget gate f (0 to 1): how much of the old cell state to keep.
2. Input gate i and candidate g: what new information to write.
3. Update the cell: c = f·c_old + i·g (a plain multiply and add).
4. Output gate o: how much of tanh(c) to show as the hidden state h.

$$
c_t = f_t \odot c_{t-1} + i_t \odot g_t \qquad h_t = o_t \odot \tanh(c_t) \qquad f_t = \sigma(W_f[h_{t-1}, x_t] + b_f)
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Sequences of hundreds of steps (text, sensors, speech) | Very long context or huge data (transformers scale better) |
| Small or medium data where transformers overfit | Speed matters (steps still run one after another) |

## Try it

```python
import torch
from torch import nn

def grad_to_first(model, length):
    torch.manual_seed(1)
    x = torch.randn(1, length, 1, requires_grad=True)
    out, _ = model(x)
    out[0, -1].sum().backward()          # how much does the FIRST input move the LAST output?
    return x.grad[0, 0].abs().item()

torch.manual_seed(0)
rnn, lstm, lstm_open = nn.RNN(1, 32, batch_first=True), nn.LSTM(1, 32, batch_first=True), nn.LSTM(1, 32, batch_first=True)
with torch.no_grad():
    lstm_open.bias_ih_l0[32:64] += 3.0   # forget gate starts mostly open (f near 0.95)
print("length   RNN       LSTM      LSTM, forget gate open")
for L in (10, 30, 60):
    print(f"{L:4d}   {grad_to_first(rnn, L):.1e}   {grad_to_first(lstm, L):.1e}   {grad_to_first(lstm_open, L):.1e}")
```

```text
length   RNN       LSTM      LSTM, forget gate open
  10   5.8e-03   3.1e-04   9.7e-02
  30   1.7e-07   2.7e-08   1.2e-01
  60   7.7e-14   3.5e-14   8.3e-02
```

## Watch out

- An untrained LSTM forgets as fast as an RNN (middle column above); the gain comes when f is near 1.
- Setting the forget-gate bias to +1 or more at the start is a common fix.

**Related:** [Recurrent Neural Network (RNN)](../rnn/README.md) · [Transformer and Self-Attention](../transformer/README.md)

[All algorithms](../../README.md)
