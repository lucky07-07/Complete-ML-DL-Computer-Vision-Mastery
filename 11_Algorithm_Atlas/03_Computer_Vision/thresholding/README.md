# Thresholding (Otsu)

**Turns a grey image into black and white by picking one brightness cut-off, chosen automatically by Otsu's method.**

<!-- visual: otsu -->

| Type | Input → output | Learns |
|---|---|---|
| Classical · segmentation | grey image → binary mask | nothing: one threshold computed from the histogram |

## How it works

1. Count how many pixels have each brightness (the histogram).
2. For every possible threshold, split the pixels into dark and bright groups.
3. Score the split: between-class variance (how far apart the two group means are, weighted by group sizes).
4. Keep the best threshold; pixels above it become white.

$$
t^* = \arg\max_t\ w_0(t)\,w_1(t)\,\big(\mu_0(t) - \mu_1(t)\big)^2
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Object and background have clearly different brightness | Lighting changes across the image (use adaptive thresholding) |
| Documents, cells under a microscope, simple masks | Objects that share the background's brightness |

## Try it

```python
import cv2
from sklearn.datasets import load_sample_image

gray = cv2.cvtColor(load_sample_image("china.jpg"), cv2.COLOR_RGB2GRAY)   # 427 x 640 photo
t, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print("Otsu's threshold:", t)
print("share of pixels above it:", round((mask > 0).mean(), 3))
_, fixed = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
print("share above a hand-picked 200:", round((fixed > 0).mean(), 3))
```

```text
Otsu's threshold: 138.0
share of pixels above it: 0.539
share above a hand-picked 200: 0.411
```

## Watch out

- Otsu maximises separation, not accuracy: with heavy noise a nearby cut can make fewer mistakes (see noise 0.16 in the visual).
- It assumes two groups; a three-tone image needs multi-level Otsu.

**Related:** [Histogram Equalization](../histogram_equalization/README.md) · [Image Segmentation (Dice, IoU)](../segmentation/README.md) · [K-Means](../../01_Machine_Learning/k_means/README.md)

[All algorithms](../../README.md)
