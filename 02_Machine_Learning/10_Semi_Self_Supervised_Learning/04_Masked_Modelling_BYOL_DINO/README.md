# Masked Modelling, BYOL and DINO

> **Time:** about 16 minutes · **Notebook:** [open the notebook](04_masked_modelling_byol_dino.ipynb)

## Meaning

Two more families of self-supervised learning:

- **Masked modelling:** hide part of the input and train the network to **fill it in**. BERT hides words in a sentence; masked autoencoders (MAE) hide most patches of an image. To fill gaps well, the network must learn how the parts of the input relate to each other.
- **BYOL and DINO (self-distillation):** a **student** network sees one view and must predict the output of a **teacher** network that sees another view. The teacher is a slowly updated average of the student (an exponential moving average), and it gets no gradients. No negatives are needed. BYOL predicts the teacher's embedding; DINO matches the teacher's softmax over many prototype outputs, with centring and sharpening to avoid collapse.

*Analogy for masking:* a fill-in-the-blanks exercise. You cannot fill in *The cat sat on the ___* without knowing something about cats and sentences.

## Why we need it

- Masked modelling is how most large language models and many vision models are pre-trained.
- BYOL and DINO avoid needing many negatives, and DINO's features separate objects well without labels.
- All of them turn plentiful unlabelled data into useful features.

## How it works

1. Masked modelling: pick a random subset of the input to hide, run the network on the rest, compute the error only on the hidden parts, update.
2. BYOL/DINO: make two views; the student encodes one, the teacher the other.
3. The student is trained to match the teacher's output; the teacher is updated as a moving average of the student.
4. Afterwards, use the encoder's features with a few labels (linear probe or fine-tuning).

## Architecture

<!-- visual: ml-masked-modelling -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/10_Semi_Self_Supervised_Learning/04_Masked_Modelling_BYOL_DINO/) to play, pause, step and change the settings.

**Try this:** a smooth signal with 40% of it hidden in one block. The model, trained on many similar signals, fills the gap with RMSE 0.096, while guessing the average signal gives 0.629. Raise the mask to 80%: too little is left to go on and the error rises to 0.445. Hiding a lot (but not everything) forces the model to learn the shape of the data.

## Input → output

| Input | Output |
|---|---|
| Unlabelled examples (text, images, signals) | An encoder that has learned the structure of the data, plus (for masked modelling) a model that fills in missing parts |

## Formula

$$
\mathcal{L}_{\text{mask}} = \frac{1}{|M|}\sum_{j \in M} (\hat{x}_j - x_j)^2, \qquad \theta_{\text{teacher}} \leftarrow m\,\theta_{\text{teacher}} + (1-m)\,\theta_{\text{student}}
$$

- $M$: the set of hidden positions
- $\hat{x}_j$: the model's fill-in for position j
- $m$: teacher momentum, close to 1 (for example 0.996)
- $\theta$: network weights

## When to use it

- Pre-training on large unlabelled collections of text, images, audio or sensor data.
- Masked modelling when the input has local structure (neighbouring words, patches, time steps).
- Not worth it for small tabular datasets, as the example below shows.

## Example

On the 8×8 digits (code below), a small network is trained to fill in a random half of the pixels of each image. After 150 epochs it fills hidden test pixels with RMSE 0.182, versus 0.270 for filling with the average pixel, so it has learned real structure. But a logistic-regression probe on its features, with 40 labels, scores 83.9%, slightly below raw pixels (85.0%). Learning to fill in does not automatically give better features for classification on a tiny dataset; at large scale (BERT, MAE, DINO) it does.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Learns from unlabelled data | Big gains appear only at large scale |
| Masked modelling is simple and needs no negatives | Collapse (everything mapping to one output) must be prevented in BYOL/DINO |
| BYOL/DINO features transfer very well at scale | Choosing the mask ratio and shape matters |

## Common mistakes

- Computing the reconstruction error on the visible parts too (it should focus on the hidden parts).
- Masking too little, which makes the task too easy to teach anything.
- Expecting a small model on a small dataset to beat simple features.

## Python implementation

```python
import numpy as np, torch, torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype(np.float32)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
lab = np.random.default_rng(0).choice(len(y_tr), 40, replace=False)
MASK = 0.5                                           # hide half of the pixels

encoder = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU())
decoder = nn.Linear(64, 64)
opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=1e-3)
def encode(x, m):                                   # m = 1 where the pixel is hidden
    return encoder(torch.cat([x * (1 - m), m], dim=1))

data, test = torch.tensor(X_tr), torch.tensor(X_te)
mean_pixel = data.mean(0)
for epoch in range(1, 151):
    for i in range(0, len(data), 128):
        xb = data[torch.randperm(len(data))[:128]]
        m = (torch.rand_like(xb) < MASK).float()
        loss = (((decoder(encode(xb, m)) - xb) ** 2) * m).sum() / m.sum()   # error on hidden pixels only
        opt.zero_grad(); loss.backward(); opt.step()
    if epoch in (1, 50, 150):
        with torch.no_grad():
            g = torch.Generator().manual_seed(1)
            m = (torch.rand(test.shape, generator=g) < MASK).float()
            err = ((((decoder(encode(test, m)) - test) ** 2) * m).sum() / m.sum()).sqrt()
        print(f"epoch {epoch:3d}  fill-in RMSE on test digits {err:.3f}")
base = ((((mean_pixel - test) ** 2) * m).sum() / m.sum()).sqrt()
print(f"baseline (fill with the average pixel): {base:.3f}")

with torch.no_grad():
    z = lambda t: encode(t, torch.zeros_like(t)).numpy()   # features of the full image
    f_tr, f_te = z(data), z(test)
for name, a, b in [("raw pixels", X_tr, X_te), ("masked-model features", normalize(f_tr), normalize(f_te))]:
    clf = LogisticRegression(C=100, max_iter=5000).fit(a[lab], y_tr[lab])
    print(f"{name:22s} 40 labels -> test accuracy {clf.score(b, y_te):.3f}")
```

Output:

```text
epoch   1  fill-in RMSE on test digits 0.338
epoch  50  fill-in RMSE on test digits 0.205
epoch 150  fill-in RMSE on test digits 0.182
baseline (fill with the average pixel): 0.270
raw pixels             40 labels -> test accuracy 0.850
masked-model features  40 labels -> test accuracy 0.839
```

## Quick questions

### Interview questions

**Q1. Why does masked modelling compute the loss only on hidden parts?**
The visible parts can simply be copied; the learning signal comes from predicting what the network could not see.

**Q2. How do BYOL and DINO avoid collapse without negatives?**
The teacher is a slow moving average of the student and receives no gradient; BYOL adds a predictor on the student side, and DINO centres and sharpens the teacher's outputs.

**Q3. Why does MAE hide as much as 75% of an image?**
Images are very redundant; hiding a little can be solved by copying neighbouring pixels, so a high ratio forces the model to understand the content.

### Check yourself

**1.** BERT is pre-trained by...
(a) predicting hidden words (b) contrasting pairs of sentences only (c) reinforcement learning (d) clustering

**2.** In BYOL and DINO the teacher is...
(a) a bigger pre-trained model (b) a moving average of the student (c) a human annotator (d) a random network that never changes

**3.** The masked-modelling loss is computed on...
(a) all pixels equally (b) only the hidden positions (c) only the labels (d) the teacher's weights

<details>
<summary><b>Answers</b></summary>

1. **(a) predicting hidden words.** It is masked language modelling.
2. **(b) a moving average of the student.** It is updated by momentum, not gradients.
3. **(b) only the hidden positions.** Visible parts can just be copied.

</details>

---

Previous: [Contrastive Learning (SimCLR and MoCo)](../03_Contrastive_Learning/README.md)
