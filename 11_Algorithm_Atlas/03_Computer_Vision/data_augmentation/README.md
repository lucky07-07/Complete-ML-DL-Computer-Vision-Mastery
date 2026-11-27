# Data Augmentation

**Makes new training images from old ones (flip, crop, rotate, recolour) while keeping the label.**

<!-- visual: augment -->

| Type | Input → output | Learns |
|---|---|---|
| Training technique | image + label → new image + same label | nothing: random transforms each epoch |

## How it works

1. Choose transforms that do not change the answer for your task.
2. Apply them randomly every time an image is loaded.
3. The model rarely sees the exact same picture twice.
4. Evaluate on clean, un-augmented images.

$$
\min_\theta\ \mathbb{E}_{(x,y)}\ \mathbb{E}_{T}\ L\big(f_\theta(T(x)),\ y\big)
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Small image datasets (fights overfitting) | Transforms that change the label (flipping digits or text) |
| The real world varies in angle, light and framing | Augmenting the test set by accident |

## Try it

```python
import torch
from torchvision.transforms import v2
from sklearn.datasets import load_sample_image

img = torch.tensor(load_sample_image("china.jpg")).permute(2, 0, 1)     # 3 x 427 x 640
augment = v2.Compose([
    v2.RandomResizedCrop(224, scale=(0.5, 1.0), antialias=True),
    v2.RandomHorizontalFlip(),
    v2.RandomRotation(15),
    v2.ColorJitter(brightness=0.4),
])
torch.manual_seed(0)
for i in range(3):
    out = augment(img)
    print(f"copy {i + 1}: shape {tuple(out.shape)}, mean brightness {out.float().mean():.1f}")
print("original mean brightness:", round(img.float().mean().item(), 1))
```

```text
copy 1: shape (3, 224, 224), mean brightness 151.3
copy 2: shape (3, 224, 224), mean brightness 143.5
copy 3: shape (3, 224, 224), mean brightness 160.5
original mean brightness: 143.7
```

## Watch out

- Each random copy differs: mean brightness 143.5 to 160.5 above for one photo.
- Crop too hard and the object may leave the picture while the label stays.

**Related:** [Vision Transformer (ViT)](../vision_transformer/README.md) · [Histogram Equalization](../histogram_equalization/README.md) · [CNN](../../02_Deep_Learning/cnn/README.md)

[All algorithms](../../README.md)
