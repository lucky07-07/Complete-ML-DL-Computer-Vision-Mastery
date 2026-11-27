# Vision Transformer (ViT)

**Cuts the image into patches, treats them like words, and runs a transformer over them.**

<!-- visual: vit-patches -->

| Type | Input → output | Learns |
|---|---|---|
| Supervised / self-supervised · images | image → class (or features) | patch embedding, attention and MLP weights |

## How it works

1. Cut the image into 16×16 patches (224×224 → 196 patches).
2. Flatten each patch and multiply by a learned matrix: one token each.
3. Add a [CLS] token and position embeddings.
4. Run transformer layers; classify from the final [CLS] token.

$$
z_0 = [x_{\text{cls}};\ x_1E;\ \dots;\ x_NE] + E_{\text{pos}} \qquad N = \frac{H W}{P^2}
$$

## When to use it

| Use it when | Avoid it when |
|---|---|
| Large datasets or a pretrained checkpoint | Small datasets trained from scratch (CNNs do better) |
| When global context across the whole image matters | Tiny devices (86.6 M parameters for ViT-B/16) |

## Try it

```python
import torch
from torchvision.models import vit_b_16

model = vit_b_16(weights=None).eval()            # architecture only, random weights
x = torch.randn(1, 3, 224, 224)
patches = model.conv_proj(x)                      # 16x16 patches -> 768 numbers each
print("patch grid:", tuple(patches.shape[2:]), "->", patches.shape[2] * patches.shape[3], "tokens + 1 [CLS]")
tokens = model._process_input(x)                  # flattened patches, before [CLS] is added
print("patch tokens:", tuple(tokens.shape), "+ [CLS] token:", tuple(model.class_token.shape))
print("parameters:", f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")
with torch.no_grad():
    print("output:", tuple(model(x).shape), "(1000 ImageNet classes)")
```

```text
patch grid: (14, 14) -> 196 tokens + 1 [CLS]
patch tokens: (1, 196, 768) + [CLS] token: (1, 1, 768)
parameters: 86.6 M
output: (1, 1000) (1000 ImageNet classes)
```

## Watch out

- Cost grows with the square of the token count: halving the patch size makes 4× the tokens.
- It has no built-in sense of locality, so it needs lots of data or pretraining.

**Related:** [Data Augmentation](../data_augmentation/README.md) · [Transformer](../../02_Deep_Learning/transformer/README.md) · [CNN](../../02_Deep_Learning/cnn/README.md)

[All algorithms](../../README.md)
