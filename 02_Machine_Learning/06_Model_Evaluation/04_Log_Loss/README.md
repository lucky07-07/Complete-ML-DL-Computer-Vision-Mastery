# Log Loss (Cross-Entropy)

> **Time:** about 12 minutes · **Notebook:** [open the notebook](04_log_loss.ipynb)

## Meaning

**Log loss** (binary or categorical cross-entropy) scores **probabilities**, not just right/wrong answers. For each example, it takes the probability the model gave to the **true** class, p, and charges −log(p). Being sure and right costs almost nothing; being sure and wrong costs a lot. The final score is the average.

*Analogy:* a weather forecaster. Saying "90% rain" on a dry day should cost more than saying "60% rain" on that day.

## Why we need it

- It is the loss that logistic regression and neural network classifiers actually minimise.
- It checks whether the probabilities can be trusted, which accuracy ignores.
- Kaggle competitions and risk models often use it as the official metric.

## How it works

1. For each example, look up the probability given to the true class, p.
2. Clip p away from 0 (for example to 1e-15) so the log is finite.
3. Compute −log(p).
4. Average over all examples.

## Architecture

<!-- visual: ml-log-loss -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/06_Model_Evaluation/04_Log_Loss/) to play, pause, step and change the settings.

**Try this:** nine predictions are correct; one is wrong. Slide the wrong one's confidence from 0.5 to 0.999. Accuracy stays at 90% the whole time, but the log loss nearly quadruples (0.22 → 0.84), because the cost of that single confident mistake rises from 0.69 to 6.9, more than all nine correct ones combined.

## Input → output

| Input | Output |
|---|---|
| True labels and predicted probabilities | One number ≥ 0 (lower is better) |

## Formula

$$
\text{LogLoss} = -\frac{1}{n}\sum_{i=1}^{n} \big[ y_i \log p_i + (1 - y_i) \log (1 - p_i) \big]
$$

- $y_i$: true label (0 or 1)
- $p_i$: predicted probability of class 1
- $n$: number of examples

## When to use it

- When the probabilities themselves are used (risk scores, betting, ranking, cost calculations).
- To compare models that will be calibrated or combined.
- As the training loss for classifiers.

## Example

In the code below, two models have the same accuracy (83.3%) on the same 6 examples. The careful one has log loss 0.364; the over-confident one has 0.776, more than double, and almost all of it comes from one prediction costing 4.6. Always predicting the base rate 0.5 gives the "know-nothing" baseline of 0.693.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Uses the full probability, not just the decision | Hard to interpret on its own |
| Smooth, so it is good for training | One confident mistake can dominate |
| Punishes over-confidence | Undefined at p = 0 without clipping |

## Common mistakes

- Passing predicted classes (0/1) instead of probabilities.
- Comparing log loss across datasets with different class balances.
- Ignoring calibration: a model can rank well yet have poor log loss.

## Python implementation

```python
import numpy as np
from sklearn.metrics import log_loss, accuracy_score

y = np.array([1, 1, 1, 0, 0, 0])
careful = np.array([0.8, 0.7, 0.4, 0.3, 0.2, 0.1])     # one mistake, made with low confidence
overconfident = np.array([0.99, 0.99, 0.01, 0.01, 0.01, 0.01])  # same mistake, made with 99% confidence
for name, p in [("careful", careful), ("over-confident", overconfident)]:
    print(f"{name:15s}: accuracy {accuracy_score(y, p >= 0.5):.3f}   log loss {log_loss(y, p):.3f}")

base = np.full(len(y), y.mean())
print(f"always predict the base rate {y.mean():.2f}: log loss {log_loss(y, base):.3f}")
print("cost of each over-confident prediction:", np.round(-np.log(np.where(y == 1, overconfident, 1 - overconfident)), 3))
```

Output:

```text
careful        : accuracy 0.833   log loss 0.364
over-confident : accuracy 0.833   log loss 0.776
always predict the base rate 0.50: log loss 0.693
cost of each over-confident prediction: [0.01  0.01  4.605 0.01  0.01  0.01 ]
```

## Quick questions

### Interview questions

**Q1. Why can't you use accuracy as a training loss?**
Accuracy changes in jumps and has zero gradient almost everywhere, so gradient descent cannot use it. Log loss is smooth and gives a useful gradient.

**Q2. What log loss does a model get that always predicts 0.5?**
log 2 ≈ 0.693 for every example, so 0.693 overall.

**Q3. How do you fix over-confident probabilities?**
Calibrate them on validation data (Platt scaling or isotonic regression), or regularise the model more.

### Check yourself

**1.** The true class gets p = 1. The log-loss cost is...
(a) 0 (b) 1 (c) infinite (d) 0.5

**2.** As p for the true class approaches 0, the cost...
(a) approaches 0 (b) approaches 1 (c) grows without limit (d) becomes negative

**3.** Two models have equal accuracy. The one with lower log loss...
(a) has better-calibrated, less over-confident probabilities (b) is always faster (c) has more features (d) has higher recall

<details>
<summary><b>Answers</b></summary>

1. **(a) 0.** −log(1) = 0.
2. **(c) grows without limit.** −log(p) → ∞.
3. **(a) has better-calibrated, less over-confident probabilities.** Log loss rewards honest probabilities.

</details>

---

Previous: [ROC and Precision-Recall Curves](../03_ROC_and_PR_Curves/README.md) · Next: [Cross-Validation](../05_Cross_Validation/README.md)
