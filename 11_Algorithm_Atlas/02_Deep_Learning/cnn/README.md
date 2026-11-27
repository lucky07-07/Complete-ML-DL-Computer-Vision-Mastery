# Convolutional Neural Network (CNN)

**Slides small learned filters over an image, so the same pattern detector works everywhere in the picture.**

<!-- visual: convolution -->

| Type | Input → output | Learns |
|---|---|---|
| Supervised · images (also audio, signals) | image → class or feature maps | the numbers inside every small kernel |

## How it works

1. A 3×3 kernel slides over the image; each position gives one multiply-and-add.
2. Many kernels give many feature maps (edges, blobs, textures).
3. Pooling shrinks the maps; deeper layers combine small patterns into bigger ones.
4. A final dense layer turns the features into class scores. Train with backprop.

$$
\text{out}[i,j] = \textstyle\sum_{u=0}^{2}\sum_{v=0}^{2} K[u,v]\cdot \text{img}[i+u,\ j+v] + b
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Images, video frames, spectrograms | Tabular data with no spatial layout |
| Data where position shifts should not change the answer | Very small datasets without pretrained weights |

## Try it

```python
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
X, y = load_digits(return_X_y=True)                         # 1,797 images of 8x8 pixels
X = torch.tensor(X / 16, dtype=torch.float32).reshape(-1, 1, 8, 8); y = torch.tensor(y)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
net = nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 8 learned 3x3 kernels
    nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(16 * 2 * 2, 10))
opt = torch.optim.Adam(net.parameters(), lr=0.01)
for epoch in range(15):
    for i in range(0, len(X_tr), 64):
        loss = nn.functional.cross_entropy(net(X_tr[i:i + 64]), y_tr[i:i + 64])
        opt.zero_grad(); loss.backward(); opt.step()
print("feature maps after layer 1:", tuple(net[0](X_te[:1]).shape))
print("parameters:", sum(p.numel() for p in net.parameters()))
print("test accuracy:", round((net(X_te).argmax(1) == y_te).float().mean().item(), 3))
```

```text
feature maps after layer 1: (1, 8, 8, 8)
parameters: 1898
test accuracy: 0.973
```

## Watch out

- Without padding, each 3×3 layer makes the image 2 pixels narrower and 2 shorter (9×12 → 7×10 in the visual).
- The visual uses fixed kernels; a CNN learns its own (the 1,898 parameters above).

**Related:** [Neural Network (MLP) and Backpropagation](../neural_network/README.md) · [Transformer and Self-Attention](../transformer/README.md) · [Autoencoder](../autoencoder/README.md)

[All algorithms](../../README.md)
