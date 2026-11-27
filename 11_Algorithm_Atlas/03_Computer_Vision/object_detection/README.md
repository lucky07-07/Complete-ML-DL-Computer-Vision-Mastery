# Object Detection and IoU

**Finds each object as a labelled box; IoU measures how well a predicted box matches the true one.**

<!-- visual: iou-detection -->

| Type | Input → output | Learns |
|---|---|---|
| Supervised · detection | image → boxes + class + score | a network (e.g. YOLO, Faster R-CNN) that outputs boxes |

## How it works

1. A CNN or transformer turns the image into features.
2. A detection head predicts many candidate boxes, each with a class and a score.
3. Duplicates are removed with non-maximum suppression.
4. Each prediction is judged by IoU with the true box: TP if IoU is at least a threshold.

$$
\text{IoU} = \frac{|A \cap B|}{|A \cup B|} \qquad \text{TP} \iff \text{IoU} \ge 0.5 \text{ (or 0.75)}
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Counting and locating objects: cars, people, defects | Only the image's class matters (plain classification is simpler) |
| When you need where, not just what | You need exact outlines (use segmentation) |

## Try it

```python
import torch
from torchvision.ops import box_iou

truth = torch.tensor([[50., 50., 150., 150.]])                 # x1, y1, x2, y2
preds = torch.tensor([[55., 55., 155., 155.],                  # small shift
                      [80., 80., 180., 180.],                  # bigger shift
                      [50., 50., 250., 150.]])                 # twice too wide
ious = box_iou(preds, truth)[:, 0]
for p, v in zip(preds.tolist(), ious.tolist()):
    print(p, f"IoU {v:.2f}", "TP" if v >= 0.5 else "FP", "at 0.5 |",
          "TP" if v >= 0.75 else "FP", "at 0.75")
```

```text
[55.0, 55.0, 155.0, 155.0] IoU 0.82 TP at 0.5 | TP at 0.75
[80.0, 80.0, 180.0, 180.0] IoU 0.32 FP at 0.5 | FP at 0.75
[50.0, 50.0, 250.0, 150.0] IoU 0.50 TP at 0.5 | FP at 0.75
```

## Watch out

- A box twice too wide still scores IoU 0.50: TP at 0.5 but FP at 0.75.
- mAP averages precision over classes and IoU thresholds; always say which IoU.

**Related:** [Non-Maximum Suppression (NMS)](../nms/README.md) · [Image Segmentation (Dice, IoU)](../segmentation/README.md) · [CNN](../../02_Deep_Learning/cnn/README.md)

[All algorithms](../../README.md)
