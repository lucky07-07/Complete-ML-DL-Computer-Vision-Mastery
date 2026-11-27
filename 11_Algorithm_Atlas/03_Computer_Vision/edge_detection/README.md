# Edge Detection (Sobel, Canny)

**Finds the places where brightness changes quickly: the outlines of objects.**

<!-- visual: edge-detection -->

| Type | Input → output | Learns |
|---|---|---|
| Classical · feature extraction | grey image → edge map | nothing: fixed kernels plus thresholds |

## How it works

1. Slide two 3×3 Sobel kernels to get the change left-right (Gx) and up-down (Gy).
2. Edge strength = √(Gx² + Gy²) at every pixel.
3. Canny then thins edges to 1 pixel wide (non-maximum suppression).
4. Two thresholds: keep strong edges, and weak ones only if connected to strong ones.

$$
G = \sqrt{G_x^2 + G_y^2} \qquad G_x = \begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix} * I
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Finding outlines, lane lines, document borders | Textured or noisy images without blurring first |
| Input to Hough lines or contour finding | Tasks where a learned CNN would do better (most recognition) |

## Try it

```python
import cv2
import numpy as np
from sklearn.datasets import load_sample_image

gray = cv2.cvtColor(load_sample_image("china.jpg"), cv2.COLOR_RGB2GRAY)
gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
mag = np.hypot(gx, gy)
print("Sobel: share of pixels with strength > 200:", round((mag > 200).mean(), 3))
for lo, hi in [(50, 100), (100, 200), (200, 300)]:
    edges = cv2.Canny(gray, lo, hi)                # thin, linked edges
    print(f"Canny thresholds {lo:3d}/{hi:3d}: edge pixels {(edges > 0).mean():.3f}")
```

```text
Sobel: share of pixels with strength > 200: 0.154
Canny thresholds  50/100: edge pixels 0.188
Canny thresholds 100/200: edge pixels 0.158
Canny thresholds 200/300: edge pixels 0.112
```

## Watch out

- Higher thresholds keep fewer edges (18.8% → 11.2% of pixels above).
- Blur first: Sobel on raw noise finds edges everywhere.

**Related:** [Harris Corner Detection](../harris_corners/README.md) · [Hough Transform](../hough_transform/README.md) · [CNN](../../02_Deep_Learning/cnn/README.md)

[All algorithms](../../README.md)
