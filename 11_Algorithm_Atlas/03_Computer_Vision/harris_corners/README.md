# Harris Corner Detection

**Finds points where brightness changes in two directions: corners that can be found again in another photo.**

<!-- visual: harris -->

| Type | Input → output | Learns |
|---|---|---|
| Classical · keypoint detection | grey image → corner points | nothing: computed from image gradients |

## How it works

1. Compute the gradients Gx and Gy at every pixel.
2. In a small window, build the 2×2 matrix of summed Gx², GxGy, Gy².
3. Its eigenvalues tell flat (both small), edge (one big) or corner (both big).
4. Score R = det − k·trace²; keep local maxima above a threshold.

$$
M = \sum_{\text{window}} \begin{bmatrix} G_x^2 & G_xG_y \\ G_xG_y & G_y^2 \end{bmatrix} \qquad R = \det M - k\,(\operatorname{tr} M)^2
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Matching two photos (panoramas, stereo) | Large changes of scale (use SIFT or ORB) |
| Tracking points between video frames | Smooth objects with no corners |

## Try it

```python
import cv2
import numpy as np

img = np.zeros((100, 160), np.float32)
cv2.rectangle(img, (20, 20), (70, 80), 1.0, -1)       # a square: 4 corners
cv2.circle(img, (120, 50), 25, 1.0, -1)               # a circle: no real corners
R = cv2.cornerHarris(img, blockSize=3, ksize=3, k=0.05)
for share in (0.01, 0.1, 0.5):
    mask = (R > share * R.max()).astype(np.uint8)
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
    xs = cents[1:, 0]
    print(f"threshold {share:4.2f} x max R: {n - 1:3d} corner blobs "
          f"({(xs < 90).sum()} on the square, {(xs >= 90).sum()} on the circle)")
```

```text
threshold 0.01 x max R:   8 corner blobs (4 on the square, 4 on the circle)
threshold 0.10 x max R:   8 corner blobs (4 on the square, 4 on the circle)
threshold 0.50 x max R:   4 corner blobs (4 on the square, 0 on the circle)
```

## Watch out

- A pixelated circle gives weak corner responses: they vanish at 0.5 x max R above.
- The threshold is relative to the strongest corner, so it changes from image to image.

**Related:** [Edge Detection (Sobel, Canny)](../edge_detection/README.md) · [Hough Transform](../hough_transform/README.md)

[All algorithms](../../README.md)
