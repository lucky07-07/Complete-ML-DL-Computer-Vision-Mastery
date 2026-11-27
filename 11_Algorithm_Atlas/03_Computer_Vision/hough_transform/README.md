# Hough Transform

**Finds straight lines by letting every edge pixel vote for all the lines that could pass through it.**

<!-- visual: hough -->

| Type | Input → output | Learns |
|---|---|---|
| Classical · shape detection | edge image → list of lines | nothing: a vote count |

## How it works

1. Write a line as ρ = x·cosθ + y·sinθ.
2. For each edge pixel, add one vote to every (θ, ρ) cell it could lie on.
3. Pixels on the same line all vote for the same cell, which becomes a peak.
4. Keep peaks with enough votes; each one is a line.

$$
\rho = x\cos\theta + y\sin\theta \qquad \text{line} \iff \text{votes}(\theta, \rho) \ge \text{threshold}
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Lane lines, document edges, building outlines | Curved shapes (needs a different parameter space) |
| Lines broken by gaps or partly hidden | Very busy edge maps (many fake peaks) |

## Try it

```python
import cv2
import numpy as np

rng = np.random.default_rng(0)
img = np.zeros((120, 160), np.uint8)
cv2.line(img, (10, 20), (150, 90), 255, 1)
cv2.line(img, (100, 5), (60, 115), 255, 1)
for x, y in rng.integers(0, [160, 120], size=(40, 2)):  # 40 noise pixels
    img[y, x] = 255
for votes in (20, 40, 80):
    lines = cv2.HoughLines(img, rho=1, theta=np.pi / 180, threshold=votes)
    found = 0 if lines is None else len(lines)
    print(f"votes needed {votes:2d}: {found:3d} lines found")
lines = cv2.HoughLines(img, 1, np.pi / 180, 80)
for rho, theta in lines[:, 0][:4]:
    print(f"  rho {rho:6.1f}  theta {np.degrees(theta):5.1f} deg")
```

```text
votes needed 20:   7 lines found
votes needed 40:   4 lines found
votes needed 80:   2 lines found
  rho   14.0  theta 116.0 deg
  rho   96.0  theta  20.0 deg
```

## Watch out

- The vote threshold decides everything: 7 lines at 20 votes, the 2 real ones at 80.
- Run edge detection first; Hough expects a clean edge map.

**Related:** [Edge Detection (Sobel, Canny)](../edge_detection/README.md) · [Harris Corner Detection](../harris_corners/README.md)

[All algorithms](../../README.md)
