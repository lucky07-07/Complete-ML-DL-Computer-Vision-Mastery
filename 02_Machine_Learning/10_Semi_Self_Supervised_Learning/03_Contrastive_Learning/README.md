# Contrastive Learning (SimCLR and MoCo)

> **Time:** about 16 minutes · **Notebook:** [open the notebook](03_contrastive_learning.ipynb)

## Meaning

**Contrastive learning** is **self-supervised**: it learns useful features from unlabelled data by inventing a task. Take an example, make two randomly changed **views** of it (crop, colour change, noise, hidden pixels). A network turns each view into a vector (an **embedding**). The training goal: the two views of the same example should have similar vectors (a **positive pair**), and views of different examples should be dissimilar (**negatives**). To succeed, the network has to learn what stays the same under the changes, which is usually what the example *is*.

- **SimCLR** uses the other examples in the same batch as negatives (big batches help).
- **MoCo** keeps a queue of embeddings from earlier batches as negatives, made by a slowly updated copy of the network, so batches can stay small.

Afterwards the projection head is thrown away and a small classifier (a **linear probe**) is trained on the features with a few labels.

## Why we need it

- Uses unlabelled data, which is plentiful, to learn features.
- A linear classifier on good self-supervised features can approach a fully supervised network (on large image datasets).
- The same features can be reused for many tasks.

## How it works

1. For each example in a batch, make two random augmented views.
2. Pass both through the encoder and a small projection head; normalise the vectors.
3. Compute similarities between all pairs, divided by a temperature τ.
4. Loss: for each view, cross-entropy for picking its partner among all other views (InfoNCE / NT-Xent).
5. After training, drop the head and use the encoder's features for downstream tasks.

## Architecture

<!-- visual: ml-contrastive -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/10_Semi_Self_Supervised_Learning/03_Contrastive_Learning/) to play, pause, step and change the settings.

**Try this:** each colour is one example, shown as two views (circle and square) on a circle of embeddings. Training pulls partners together and pushes everything else away. With temperature 0.3 the loss falls to 0.981, partners end with similarity 1.000 and non-partners at −0.142 on average. Change τ and compare the readouts: a smaller τ makes the loss focus on the hardest negatives.

## Input → output

| Input | Output |
|---|---|
| Unlabelled examples and a set of random augmentations | An encoder that turns each example into a feature vector; a small labelled set then trains a classifier on top |

## Formula

$$
\ell_i = -\log \frac{\exp(\text{sim}(z_i, z_{i'})/\tau)}{\sum_{k \ne i} \exp(\text{sim}(z_i, z_k)/\tau)}
$$

- $z_i, z_{i'}$: embeddings of the two views of the same example
- $\text{sim}$: cosine similarity
- $\tau$: temperature: smaller values focus on the hardest negatives
- $k$: every other view in the batch

## When to use it

- Lots of unlabelled data and few labels (images, audio, text, sensor data).
- You know which changes should not change the meaning (these become the augmentations).
- Not worth it for small tabular datasets: the gain is small, as in the example below.

## Example

On the 8×8 digits (code below), an encoder trained with the SimCLR loss on 1,257 unlabelled images, using hidden-pixel and noise augmentations, lowers the loss from 5.715 to 3.921 in 100 epochs. A logistic-regression probe on its features with only 40 labels scores 87.8% on the test set, versus 85.0% on raw pixels with the same 40 labels and 79.4% on the untrained encoder. The gain is small because 8×8 digits are already simple; on large image collections the gap between raw pixels and contrastive features is much bigger.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Learns from unlabelled data | Needs good augmentations (domain knowledge) |
| Features transfer to many tasks | Needs many negatives (big batches or a queue) |
| Strong results on images and audio at scale | Training is expensive at real scale |

## Common mistakes

- Augmentations that change the meaning (rotating a 6 into a 9), which teaches the wrong invariance.
- Evaluating the projection-head output instead of the encoder features.
- Judging the method on a tiny, already-easy dataset.

## Python implementation

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype(np.float32)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
lab = np.random.default_rng(0).choice(len(y_tr), 40, replace=False)   # only 40 labels for the probe

def augment(xb):                       # a random "view": hide 30% of pixels, add noise
    return xb * (torch.rand_like(xb) > 0.3) + 0.2 * torch.randn_like(xb)

def nt_xent(z1, z2, tau=0.2):          # SimCLR loss: find your partner among 2n-1 others
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.T / tau
    sim.fill_diagonal_(-1e9)
    n = len(z1)
    partner = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)])
    return F.cross_entropy(sim, partner)

encoder = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 64))
head = nn.Sequential(nn.ReLU(), nn.Linear(64, 64))           # projection head, thrown away later
opt = torch.optim.Adam(list(encoder.parameters()) + list(head.parameters()), lr=1e-3)

def probe(features):                   # linear probe: logistic regression on 40 labels
    with torch.no_grad():
        f_tr, f_te = features(torch.tensor(X_tr)).numpy(), features(torch.tensor(X_te)).numpy()
    clf = LogisticRegression(C=100, max_iter=5000).fit(normalize(f_tr[lab]), y_tr[lab])
    return clf.score(normalize(f_te), y_te)

print("before training: probe accuracy", round(probe(encoder), 3))

data = torch.tensor(X_tr)              # all 1257 training images, labels NOT used
for epoch in range(1, 101):
    perm = torch.randperm(len(data))
    for i in range(0, len(data), 256):
        xb = data[perm[i:i + 256]]
        loss = nt_xent(head(encoder(augment(xb))), head(encoder(augment(xb))))
        opt.zero_grad(); loss.backward(); opt.step()
    if epoch in (1, 25, 100):
        print(f"epoch {epoch:3d}  contrastive loss {loss.item():.3f}  probe accuracy {probe(encoder):.3f}")

raw = LogisticRegression(C=100, max_iter=5000).fit(X_tr[lab], y_tr[lab]).score(X_te, y_te)
print("raw pixels, same 40 labels:      ", round(raw, 3))
print("contrastive features, 40 labels: ", round(probe(encoder), 3))
```

Output:

```text
before training: probe accuracy 0.794
epoch   1  contrastive loss 5.715  probe accuracy 0.794
epoch  25  contrastive loss 4.230  probe accuracy 0.872
epoch 100  contrastive loss 3.921  probe accuracy 0.878
raw pixels, same 40 labels:       0.85
contrastive features, 40 labels:  0.878
```

## Quick questions

### Interview questions

**Q1. Why are negatives needed in contrastive learning?**
Without them, the network could map every input to the same vector: partners would match perfectly and nothing useful would be learned (collapse).

**Q2. What does the temperature τ do?**
It sharpens or flattens the softmax over similarities. A small τ focuses the loss on the hardest negatives (most similar non-partners).

**Q3. How does MoCo differ from SimCLR?**
MoCo keeps a queue of negatives from past batches, encoded by a momentum (slowly averaged) copy of the encoder, so it does not need huge batches.

### Check yourself

**1.** A positive pair in contrastive learning is...
(a) two examples of the same class (b) two augmented views of the same example (c) an example and its label (d) two random examples

**2.** After contrastive pre-training, we usually...
(a) keep the projection head for the classifier (b) drop the head and train a small classifier on the encoder features (c) delete the encoder (d) retrain from scratch

**3.** Augmentations should...
(a) change the meaning of the example (b) keep the meaning but change the surface details (c) always rotate by 180 degrees (d) be the same for both views

<details>
<summary><b>Answers</b></summary>

1. **(b) two augmented views of the same example.** No labels are used.
2. **(b) drop the head and train a small classifier on the encoder features.** That is the linear probe.
3. **(b) keep the meaning but change the surface details.** The network learns what stays the same.

</details>

---

Previous: [Label Propagation](../02_Label_Propagation/README.md) · Next: [Masked Modelling, BYOL and DINO](../04_Masked_Modelling_BYOL_DINO/README.md)
