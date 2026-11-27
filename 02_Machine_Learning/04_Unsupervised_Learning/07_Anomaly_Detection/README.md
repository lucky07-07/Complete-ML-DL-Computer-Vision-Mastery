# Anomaly Detection with Isolation Forest

> **Time:** about 14 minutes · **Notebook:** [open the notebook](07_anomaly_detection.ipynb)

## Meaning

**Anomaly detection** finds rare examples that do not look like the rest: fraud, faulty machines, intrusions. An **isolation forest** uses a simple idea: if you keep cutting the data with **random** lines, an unusual point gets **isolated after very few cuts**, while a normal point inside a crowd needs many. Short average path length means anomaly.

## Why we need it

- Labels for rare events are scarce; anomaly detection works without them.
- Isolation forest is fast, handles many features and needs no distance calculations.
- Gives a score you can rank and threshold.

## How it works

1. Take a random sample of the data (for example 256 rows).
2. Build an isolation tree: pick a random feature and a random cut between its min and max; repeat in each part until points are alone or a depth limit is hit.
3. Build many such trees.
4. For each point, average the number of cuts needed to isolate it (the **path length**).
5. Turn it into a score; points above a threshold (or the top few %) are anomalies.

## Architecture

<!-- visual: ml-isolation-forest -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/04_Unsupervised_Learning/07_Anomaly_Detection/) to play, pause, step and change the settings.

**Try this:** compare the two panels: the outlier is boxed in after only 3 random cuts, the normal point needs 12. In the score map, red areas get high scores. Move the *anomaly score threshold* down to 0.45 and many ordinary points get flagged; up to 0.75 and only the most extreme remain.

## Input → output

| Input | Output |
|---|---|
| Unlabelled rows (usually mostly normal) | An anomaly score per row, and a flag above a threshold |

## Formula

$$
s(x) = 2^{-\,E[h(x)]\,/\,c(n)}, \qquad c(n) = 2H(n-1) - \frac{2(n-1)}{n}
$$

- $h(x)$: path length: number of cuts needed to isolate x in one tree
- $E[h(x)]$: its average over all trees
- $c(n)$: average path length for n points, used to normalise
- $H(i)$: harmonic number, about ln(i) + 0.577

## When to use it

- Fraud, defects and intrusion detection with few or no labels.
- Many features, large data.
- If you have enough labelled anomalies, a supervised classifier usually works better.

## Example

A bank scores every card transaction with an isolation forest trained on normal behaviour. The 0.1% with the highest scores are sent for review, catching unusual amounts at unusual times and places.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Fast, scales to big data | Needs a threshold or contamination guess |
| No distance or density estimates needed | Axis-parallel cuts can miss some anomaly shapes |
| Few settings | Scores are relative, not probabilities |

## Common mistakes

- Setting `contamination` far from the true anomaly rate.
- Evaluating with accuracy: with 1% anomalies, flagging nothing is 99% accurate. Use precision and recall.
- Including obvious ID or time-stamp columns that make every row unique.

## Python implementation

```python
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score

rng = np.random.default_rng(0)
normal = rng.normal(0, 1, (1000, 2))
anomalies = rng.uniform(-6, 6, (20, 2))
anomalies = anomalies[np.abs(anomalies).max(axis=1) > 3.5]
X = np.vstack([normal, anomalies])
truth = np.r_[np.zeros(len(normal)), np.ones(len(anomalies))]
print("rows:", len(X), " true anomalies:", len(anomalies))

iso = IsolationForest(n_estimators=200, contamination=0.015, random_state=0).fit(X)
flag = (iso.predict(X) == -1).astype(int)
print("flagged:", flag.sum(), " precision:", round(precision_score(truth, flag), 3), " recall:", round(recall_score(truth, flag), 3))

# score_samples: lower = more anomalous (sklearn flips the sign of the paper's score)
s = iso.score_samples([[0, 0], [2.5, 0], [5, 5]])
print("scores for a central point, an edge point and a far point:", s.round(3))
```

Output:

```text
rows: 1013  true anomalies: 13
flagged: 16  precision: 0.812  recall: 1.0
scores for a central point, an edge point and a far point: [-0.389 -0.575 -0.784]
```

## Quick questions

### Interview questions

**Q1. Why are anomalies isolated with fewer random cuts?**
They are few and sit in sparse regions far from other points, so a random cut is likely to separate them early. Normal points are surrounded by many others and need many cuts.

**Q2. How do you evaluate an anomaly detector?**
With labelled examples if you have some: precision, recall, PR-AUC, or precision at the top k flagged. Accuracy is misleading because anomalies are rare.

**Q3. What does the contamination parameter do?**
It sets the threshold so that roughly that fraction of the training data is flagged; it does not change the scores themselves.

### Check yourself

**1.** In an isolation forest, an anomaly has a ... path length.
(a) long (b) short (c) zero (d) random

**2.** Isolation trees choose split thresholds...
(a) by Gini impurity (b) at random (c) at the median (d) with gradient descent

**3.** With 1% anomalies, a model that flags nothing has accuracy...
(a) 1% (b) 50% (c) 99% (d) 0%

<details>
<summary><b>Answers</b></summary>

1. **(b) short.** It is isolated quickly.
2. **(b) at random.** Randomness is the whole idea.
3. **(c) 99%.** Which is why accuracy is useless here.

</details>

---

Previous: [t-SNE and UMAP](../06_tSNE_and_UMAP/README.md) · Next: [Association Rules (Apriori)](../08_Association_Rules/README.md)
