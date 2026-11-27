# Diffusion Model

**Learns to remove noise step by step, so it can turn pure noise into a brand-new picture.**

<!-- visual: diffusion -->

| Type | Input → output | Learns |
|---|---|---|
| Generative (self-supervised) | noise → new sample (image, audio) | a network that predicts the noise in a noisy input |

## How it works

1. Forward: mix a real picture with Gaussian noise, more at every step t.
2. Train a network: given the noisy picture and t, predict the noise that was added.
3. Generate: start from pure noise and subtract the predicted noise a little at a time.
4. After all steps a clean, new sample remains.

$$
x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon \qquad L = \lVert \epsilon - \epsilon_\theta(x_t, t) \rVert^2
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| High-quality image, audio and video generation | You need samples very fast (many network calls per sample) |
| Editing or filling in parts of images | Small compute budgets for training |

## Try it

```python
import numpy as np

rng = np.random.default_rng(0)
x0 = np.where(rng.random(1000) > 0.5, 1.0, -1.0)      # a "picture" of 1000 pixels
T, s = 50, 0.008
f = lambda t: np.cos(((t / T + s) / (1 + s)) * np.pi / 2) ** 2
for t in (0, 10, 25, 40, 50):
    a = f(t) / f(0)
    noise = rng.standard_normal(1000)
    xt = np.sqrt(a) * x0 + np.sqrt(1 - a) * noise       # forward process, one jump
    back = (xt - np.sqrt(1 - a) * noise) / np.sqrt(a) if a > 0 else None
    corr = np.corrcoef(x0, xt)[0, 1]
    ok = "exact" if back is not None and np.allclose(back, x0) else "impossible"
    print(f"t={t:2d}  picture share {np.sqrt(a):.2f}  corr(picture, x_t) {corr:+.2f}  undo with true noise: {ok}")
```

```text
t= 0  picture share 1.00  corr(picture, x_t) +1.00  undo with true noise: exact
t=10  picture share 0.95  corr(picture, x_t) +0.95  undo with true noise: exact
t=25  picture share 0.70  corr(picture, x_t) +0.72  undo with true noise: exact
t=40  picture share 0.31  corr(picture, x_t) +0.30  undo with true noise: exact
t=50  picture share 0.00  corr(picture, x_t) -0.00  undo with true noise: impossible
```

## Watch out

- Knowing the true noise undoes the mix exactly (above); the network only estimates it.
- At the last step no picture is left, so a new sample depends only on the model.

**Related:** [Autoencoder](../autoencoder/README.md) · [Transformer and Self-Attention](../transformer/README.md)

[All algorithms](../../README.md)
