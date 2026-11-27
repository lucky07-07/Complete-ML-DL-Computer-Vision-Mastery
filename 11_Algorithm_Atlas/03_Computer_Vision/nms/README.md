# Non-Maximum Suppression (NMS)

**Removes duplicate boxes: keep the most confident one, drop the others that overlap it too much.**

<!-- visual: nms -->

| Type | Input → output | Learns |
|---|---|---|
| Post-processing · detection | many scored boxes → one box per object | nothing: an IoU threshold |

## How it works

1. Sort the boxes by score, highest first.
2. Keep the top box.
3. Remove every remaining box whose IoU with it is at least the threshold.
4. Repeat with the next box still left.

$$
\text{keep } b_i \iff \max_{j \in \text{kept}} \text{IoU}(b_i, b_j) < \tau
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| After almost every box detector (YOLO, SSD, Faster R-CNN) | Crowds of heavily overlapping objects (try Soft-NMS) |
| Any task that predicts overlapping candidates | End-to-end detectors like DETR that predict unique boxes |

## Try it

```python
import torch
from torchvision.ops import nms

boxes = torch.tensor([[10., 10., 60., 60.], [12., 12., 62., 62.], [8., 8., 58., 64.],   # object A
                      [100., 20., 150., 80.], [103., 22., 150., 84.],                 # object B
                      [130., 25., 180., 85.]])                                        # object C, next to B
scores = torch.tensor([0.95, 0.90, 0.60, 0.88, 0.70, 0.85])
for thr in (0.2, 0.5, 0.9):
    keep = nms(boxes, scores, iou_threshold=thr)
    print(f"IoU threshold {thr}: keep boxes {keep.tolist()}")
```

```text
IoU threshold 0.2: keep boxes [0, 3]
IoU threshold 0.5: keep boxes [0, 3, 5]
IoU threshold 0.9: keep boxes [0, 1, 3, 5, 4, 2]
```

## Watch out

- Too low a threshold removes a real neighbour: at 0.2 object C is lost above.
- Too high keeps duplicates: at 0.9 all six boxes survive.

**Related:** [Object Detection and IoU](../object_detection/README.md) · [Image Segmentation (Dice, IoU)](../segmentation/README.md)

[All algorithms](../../README.md)
