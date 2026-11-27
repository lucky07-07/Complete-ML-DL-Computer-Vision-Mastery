# Autoencoder

**Squeezes the input into a few numbers, then rebuilds it. What survives the squeeze is a compact summary.**

<!-- visual: autoencoder -->

| Type | Input → output | Learns |
|---|---|---|
| Unsupervised (self-supervised) | input → small code → rebuilt input | an encoder and a decoder network |

## How it works

1. Encoder: map the input to a short code (the bottleneck).
2. Decoder: map the code back to the input's size.
3. Loss: how far the rebuild is from the original (e.g. mean squared error).
4. Train both together; use the code for compression, denoising or anomaly detection.

$$
z = \text{enc}(x) \qquad \hat{x} = \text{dec}(z) \qquad L = \lVert x - \hat{x} \rVert^2
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Compressing data or making features without labels | You only need a linear summary (PCA is simpler and exact) |
| Anomaly detection: unusual inputs rebuild badly | You want to generate new samples (use a VAE or diffusion) |

## Try it

```python
import torch
from torch import nn
from sklearn.datasets import load_digits

X = torch.tensor(load_digits().data / 16, dtype=torch.float32)   # 64 numbers per image
for size in (2, 8, 32):
    torch.manual_seed(0)
    enc = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, size))
    dec = nn.Sequential(nn.Linear(size, 32), nn.ReLU(), nn.Linear(32, 64))
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.005)
    for epoch in range(300):
        loss = nn.functional.mse_loss(dec(enc(X)), X)          # rebuild the input
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"bottleneck {size:2d} numbers: rebuild error {loss.item():.4f}")
```

```text
bottleneck  2 numbers: rebuild error 0.0395
bottleneck  8 numbers: rebuild error 0.0198
bottleneck 32 numbers: rebuild error 0.0120
```

## Watch out

- A linear autoencoder with a 1-number code learns the same line as PCA (see the visual).
- Too wide a bottleneck just copies the input and learns nothing useful.

**Related:** [Convolutional Neural Network (CNN)](../cnn/README.md) · [Diffusion Model](../diffusion/README.md) · [PCA](../../01_Machine_Learning/pca/README.md)

[All algorithms](../../README.md)
