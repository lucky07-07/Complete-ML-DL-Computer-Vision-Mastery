# Image Segmentation (Dice, IoU)

**Gives every pixel a label, so the output is an exact outline instead of a box.**

<!-- visual: segmentation-dice -->

| Type | Input → output | Learns |
|---|---|---|
| Supervised · dense prediction | image → mask (one label per pixel) | an encoder-decoder network such as U-Net |

## How it works

1. An encoder shrinks the image into features (what is there).
2. A decoder grows them back to full size (where exactly).
3. Skip connections pass fine detail from encoder to decoder (U-Net).
4. Train with per-pixel cross-entropy or Dice loss; judge with IoU or Dice.

$$
\text{IoU} = \frac{TP}{TP + FP + FN} \qquad \text{Dice} = \frac{2\,TP}{2\,TP + FP + FN}
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Medical scans, road scenes, satellite land cover | Boxes are enough (detection is cheaper to label) |
| When object shape or area matters | You have no pixel-level labels |

## Try it

```python
import numpy as np

truth = np.zeros((64, 64), bool); truth[16:48, 16:48] = True      # a 32 x 32 object
def scores(pred):
    tp = (pred & truth).sum(); fp = (pred & ~truth).sum(); fn = (~pred & truth).sum()
    return tp / (tp + fp + fn), 2 * tp / (2 * tp + fp + fn)
for shift in (0, 2, 4, 8, 16):
    pred = np.roll(truth, shift, axis=1)                           # same shape, moved right
    iou, dice = scores(pred)
    print(f"shift {shift:2d} px: IoU {iou:.2f}  Dice {dice:.2f}")
```

```text
shift  0 px: IoU 1.00  Dice 1.00
shift  2 px: IoU 0.88  Dice 0.94
shift  4 px: IoU 0.78  Dice 0.88
shift  8 px: IoU 0.60  Dice 0.75
shift 16 px: IoU 0.33  Dice 0.50
```

## Watch out

- Dice is always at least IoU: a 16-pixel shift gives IoU 0.33 but Dice 0.50.
- Report which one you use; they are not comparable across papers.

**Related:** [Object Detection and IoU](../object_detection/README.md) · [Thresholding (Otsu)](../thresholding/README.md) · [Autoencoder](../../02_Deep_Learning/autoencoder/README.md)

[All algorithms](../../README.md)
