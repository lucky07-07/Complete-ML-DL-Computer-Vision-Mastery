# Histogram Equalization

**Stretches a dull, low-contrast image so its brightness values use the full range.**

<!-- visual: hist-eq -->

| Type | Input → output | Learns |
|---|---|---|
| Classical · image enhancement | grey image → grey image | nothing: a mapping computed from the histogram |

## How it works

1. Build the histogram of grey levels.
2. Add it up from dark to bright: the cumulative distribution (CDF).
3. Map each grey level to its CDF value, scaled to 0-255.
4. Crowded levels get pulled apart; brightness order is kept.

$$
v' = \operatorname{round}\!\left(\frac{\text{CDF}(v) - \text{CDF}_{\min}}{N - \text{CDF}_{\min}} \times 255\right)
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Dark or washed-out photos, X-rays, satellite images | Images that already look natural (it can over-boost) |
| A pre-processing step before classical feature detection | Noisy images (noise gets stretched too) |

## Try it

```python
import cv2
import numpy as np
from sklearn.datasets import load_sample_image

gray = cv2.cvtColor(load_sample_image("china.jpg"), cv2.COLOR_RGB2GRAY)
dull = (gray * 0.3 + 90).astype(np.uint8)          # squeeze into a narrow grey band
eq = cv2.equalizeHist(dull)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(dull)
for name, im in [("dull", dull), ("equalized", eq), ("CLAHE", clahe)]:
    print(f"{name:9s} range {im.min():3d}-{im.max():3d}   std {im.std():5.1f}")
```

```text
dull      range  90-166   std  24.8
equalized range   0-255   std  75.1
CLAHE     range  46-210   std  37.3
```

## Watch out

- Global equalization uses the full 0-255 range; CLAHE (per tile, with a limit) is gentler.
- Apply it to the brightness channel only, not to each colour channel separately.

**Related:** [Thresholding (Otsu)](../thresholding/README.md) · [Edge Detection (Sobel, Canny)](../edge_detection/README.md) · [Data Augmentation](../data_augmentation/README.md)

[All algorithms](../../README.md)
