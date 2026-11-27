# Naive Bayes

> **Time:** about 15 minutes · **Notebook:** [open the notebook](05_naive_bayes.ipynb)

## Meaning

**Naive Bayes** classifies by asking: *given what I see, which class is most likely?* It starts with the **prior** (how common each class is), then multiplies by the **likelihood** of each feature under that class. It is "naive" because it assumes the features are independent of each other once you know the class, so it can multiply their likelihoods one by one.

## Why we need it

- Trains in one pass by counting: extremely fast, even on millions of documents.
- Works well for text (word counts) and as a strong baseline.
- Shows clearly how evidence updates a belief.

## How it works

1. **Prior:** estimate $P(\text{class})$ from how often each class appears.
2. **Likelihoods:** for each class and feature, estimate $P(\text{feature} \mid \text{class})$ (counts for words, a bell curve for numbers).
3. For a new example, multiply the prior by each feature's likelihood.
4. **Normalise** so the class scores add up to 1, and pick the biggest.

## Architecture

<!-- visual: ml-naive-bayes -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/02_Supervised_Learning/05_Naive_Bayes/) to play, pause, step and change the settings.

**Try this:** the two bell curves are the likelihoods of *links* and *% CAPITALS* for spam and normal mail. Move the *new email* sliders and watch prior × likelihood × likelihood become the final bars. Raise *P(spam) before reading*: the same evidence now tips more easily to spam.

## Input → output

| Input | Output |
|---|---|
| Feature values (word counts, measurements) | Probability of each class, and the most likely class |

## Formula

$$
P(c \mid x_1,\dots,x_d) \propto P(c)\prod_{j=1}^{d} P(x_j \mid c)
$$

- $P(c)$: prior: how common class c is
- $P(x_j \mid c)$: likelihood of feature j's value in class c
- $\propto$: "proportional to": divide by the total to get probabilities

## When to use it

- Text classification: spam filtering, topic and sentiment tagging.
- Very large data or a need for instant training.
- Less suitable when features are strongly dependent and exact probabilities matter.

## Example

A spam filter counts how often words like "free" and "winner" appear in spam vs normal mail. A new email with both words gets a high spam probability even if neither word alone is decisive.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Very fast training and prediction | Independence assumption is rarely true |
| Works with little data | Probabilities are often over-confident |
| Handles thousands of features (words) | A word never seen in a class gives zero probability without smoothing |

## Common mistakes

- Forgetting smoothing (Laplace, alpha = 1), so one unseen word zeroes out a class.
- Trusting its probabilities as calibrated; the ranking is usually better than the numbers.
- Using Gaussian NB on counts, or Multinomial NB on negative numbers.

## Python implementation

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB, GaussianNB

texts = ["win a free prize now", "free money winner", "claim your free reward",
         "meeting at noon tomorrow", "project report attached", "lunch with the team today",
         "winner claim prize", "notes from the meeting"]
labels = [1, 1, 1, 0, 0, 0, 1, 0]          # 1 = spam
vec = CountVectorizer()
X = vec.fit_transform(texts)
nb = MultinomialNB(alpha=1.0).fit(X, labels)
for t in ["free prize meeting", "team report tomorrow"]:
    p = nb.predict_proba(vec.transform([t]))[0]
    print(f"{t!r:26} P(spam) = {p[1]:.3f}")

# Peek inside: which words push towards spam?
import numpy as np
ratio = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
order = np.argsort(ratio)
words = vec.get_feature_names_out()
print("most spammy:", list(words[order[-4:]]), "\nmost normal:", list(words[order[:4]]))

# Gaussian Naive Bayes on numeric features
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
Xw, yw = load_wine(return_X_y=True)
print("Gaussian NB on wine, 5-fold accuracy:", cross_val_score(GaussianNB(), Xw, yw, cv=5).mean().round(3))
```

Output:

```text
'free prize meeting'       P(spam) = 0.824
'team report tomorrow'     P(spam) = 0.128
most spammy: ['claim', 'winner', 'prize', 'free'] 
most normal: ['meeting', 'the', 'from', 'at']
Gaussian NB on wine, 5-fold accuracy: 0.966
```

## Quick questions

### Interview questions

**Q1. Why is it called naive?**
It assumes all features are independent given the class, which is almost never exactly true. It works surprisingly well anyway, especially for ranking.

**Q2. What is Laplace smoothing?**
Adding a small count (usually 1) to every word in every class, so a word never seen in training does not make a class's probability exactly zero.

**Q3. Which Naive Bayes variant would you use for word counts, and for real-valued measurements?**
Multinomial NB for counts; Gaussian NB for continuous measurements; Bernoulli NB for yes/no features.

### Check yourself

**1.** The prior P(spam) is...
(a) the probability of a word given spam (b) how common spam is before looking at the email (c) the final answer (d) always 0.5

**2.** Naive Bayes assumes features are...
(a) normally distributed (b) independent given the class (c) scaled (d) binary

**3.** Without smoothing, one unseen word can...
(a) double the probability (b) make a class probability zero (c) change the prior (d) nothing

<details>
<summary><b>Answers</b></summary>

1. **(b) how common spam is before looking at the email.** It is the starting belief.
2. **(b) independent given the class.** That allows multiplying the likelihoods.
3. **(b) make a class probability zero.** A zero likelihood multiplies everything to zero.

</details>

---

Previous: [K-Nearest Neighbours (k-NN)](../04_K_Nearest_Neighbours/README.md) · Next: [Support Vector Machines (SVM)](../06_Support_Vector_Machines/README.md)
