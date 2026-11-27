# Self-Training and Pseudo-Labelling

> **Time:** about 14 minutes · **Notebook:** [open the notebook](01_self_training_and_pseudo_labelling.ipynb)

## Meaning

**Self-training** starts with a model trained on the few labelled examples. It then predicts the unlabelled examples, keeps the predictions it is **most confident** about as **pseudo-labels**, adds them to the training set and trains again. Repeat until nothing confident is left.

*Analogy:* a student who has done 10 solved exercises tries 100 unsolved ones, checks only the answers they are very sure of against nothing but their own confidence, and studies those as if they were solved examples. It helps if their confident answers are usually right, and it hurts if they are confidently wrong.

## Why we need it

- Labels are expensive (a doctor, a lawyer, a translator), but unlabelled data is often cheap.
- Works with any classifier that outputs probabilities.
- Pseudo-labelling is still used in modern deep learning (for example to label huge image or speech collections).

## How it works

1. Train a model on the labelled examples only.
2. Predict every unlabelled example and get a confidence (the highest class probability).
3. Add the examples above a confidence threshold, with their predicted class, to the training set.
4. Retrain and repeat until no new example passes the threshold (or a round limit).
5. Evaluate on a test set that was never pseudo-labelled.

## Architecture

<!-- visual: ml-self-training -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/10_Semi_Self_Supervised_Learning/01_Self_Training_and_Pseudo_Labelling/) to play, pause, step and change the settings.

**Try this:** with 6 labels, the 1-nearest-neighbour model scores 72.0%. Watch it add its 10 most confident guesses per round: after 12 rounds it reaches 84.8%, with only 3 wrong pseudo-labels. Raise *added per round* to 60 and it takes uncertain guesses too early; accuracy only reaches 73.3%. Confidence is the safety valve.

## Input → output

| Input | Output |
|---|---|
| A few labelled examples and many unlabelled ones | A classifier trained on both, plus a pseudo-label for each unlabelled example it trusted |

## Formula

$$
\hat{y}_i = \arg\max_c p(c \mid x_i), \quad \text{add } (x_i, \hat{y}_i) \text{ if } \max_c p(c \mid x_i) \ge \tau
$$

- $p(c \mid x_i)$: the model's probability that example i is class c
- $\hat{y}_i$: the pseudo-label (the most likely class)
- $\tau$: the confidence threshold

## When to use it

- You have a few hundred labels or fewer, and many unlabelled examples from the same distribution.
- The base model's confident predictions are usually correct (check on a labelled validation set).
- Avoid when classes overlap heavily: confident mistakes then reinforce themselves.

## Example

On the handwritten digits (code below), logistic regression trained on 40 labelled images scores 84.8% on the test set. Self-training with a 0.5 threshold pseudo-labels 1,210 more images (170 of them wrongly) and reaches 88.0%; with 0.7 it reaches 87.8%. With 0.9 the result drops to 81.3%, below the start, and with 0.99 almost nothing passes (3 images), so nothing changes. Training on all 1,257 true labels would give 96.7%, so self-training closed only part of the gap.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Simple and model-agnostic | Confident mistakes reinforce themselves (confirmation bias) |
| Uses cheap unlabelled data | Needs calibrated probabilities |
| Easy to inspect: pseudo-labels can be audited | The gain is often modest and depends on the threshold |

## Common mistakes

- Evaluating on data that was pseudo-labelled, which hides the errors.
- Assuming a higher threshold is always safer (here 0.9 was worse than 0.5).
- Using unlabelled data from a different distribution than the test data.

## Python implementation

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import SelfTrainingClassifier

X, y = load_digits(return_X_y=True)
X = X / 16.0
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
rng = np.random.default_rng(0)
labelled = rng.choice(len(y_tr), 40, replace=False)
y_partial = np.full(len(y_tr), -1)          # -1 means "no label"
y_partial[labelled] = y_tr[labelled]
print("training rows:", len(y_tr), " labelled:", (y_partial != -1).sum())

make = lambda: LogisticRegression(C=10, max_iter=2000)
base = make().fit(X_tr[labelled], y_tr[labelled])
print("supervised only, 40 labels: test accuracy", round(base.score(X_te, y_te), 3))

for thr in [0.5, 0.7, 0.9, 0.99]:
    st = SelfTrainingClassifier(make(), threshold=thr, max_iter=20).fit(X_tr, y_partial)
    added = (st.labeled_iter_ > 0).sum()
    wrong = ((st.transduction_ != y_tr) & (st.labeled_iter_ > 0)).sum()
    print(f"threshold {thr}: pseudo-labelled {added:4d}, wrong {wrong:3d}, rounds {st.n_iter_}, test accuracy {st.score(X_te, y_te):.3f}")

full = make().fit(X_tr, y_tr)
print("all labels (upper bound): test accuracy", round(full.score(X_te, y_te), 3))
```

Output:

```text
training rows: 1257  labelled: 40
supervised only, 40 labels: test accuracy 0.848
threshold 0.5: pseudo-labelled 1210, wrong 170, rounds 5, test accuracy 0.880
threshold 0.7: pseudo-labelled 1167, wrong 128, rounds 10, test accuracy 0.878
threshold 0.9: pseudo-labelled 1033, wrong 155, rounds 16, test accuracy 0.813
threshold 0.99: pseudo-labelled    3, wrong   0, rounds 2, test accuracy 0.848
all labels (upper bound): test accuracy 0.967
```

## Quick questions

### Interview questions

**Q1. What is confirmation bias in self-training?**
If the model confidently mislabels an example, training on that pseudo-label makes it even more confident in the same mistake, and the error spreads to similar examples.

**Q2. Why does the threshold matter?**
Too low adds many wrong labels; too high adds almost nothing. The best value depends on how well calibrated the model's probabilities are, so tune it on a labelled validation set.

**Q3. What is the difference between self-training and active learning?**
Self-training labels the confident examples itself. Active learning asks a human to label the most uncertain examples.

### Check yourself

**1.** A pseudo-label is...
(a) a label written by an expert (b) the model's own prediction used as a training label (c) a random label (d) the test label

**2.** Self-training adds examples whose...
(a) loss is highest (b) confidence is above a threshold (c) features are missing (d) label is known

**3.** The main risk of self-training is...
(a) too few parameters (b) confident mistakes reinforcing themselves (c) slow inference (d) needing a GPU

<details>
<summary><b>Answers</b></summary>

1. **(b) the model's own prediction used as a training label.** The model labels the example itself.
2. **(b) confidence is above a threshold.** Only confident guesses are trusted.
3. **(b) confident mistakes reinforcing themselves.** Wrong pseudo-labels feed back into training.

</details>

---

Next: [Label Propagation](../02_Label_Propagation/README.md)
