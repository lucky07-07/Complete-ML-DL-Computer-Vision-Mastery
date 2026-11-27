# Answer Key - Algebra Chapter Quiz

> Attempt the [quiz](../01_Chapter_Quizzes/00_Mathematics_01_Algebra_Quiz.md) first. Every number below was checked by running the code shown.

---

## Part A - Multiple choice

| Q | Answer | Why |
|---|---|---|
| 1 | **(b) 13** | $g(1) = 5$ first, then $f(5) = 15 - 2 = 13$. |
| 2 | **(b)** $\frac{y + 8}{4}$ | Undo "−8" (add 8), then undo "×4" (divide by 4). |
| 3 | **(a)** $y = 2x + 1$ | Slope $\frac{13 - 5}{6 - 2} = 2$; $b = 5 - 2 \times 2 = 1$. |
| 4 | **(c) infinitely many** | The second equation is the first doubled (same line); determinant $2 \times 6 - 3 \times 4 = 0$. |
| 5 | **(b) 10** | $\sqrt{36 + 64}$. |
| 6 | **(b) −2** | $10^{-2} = 0.01$. |
| 7 | **(c)** $\ln(ab)$ | Logs turn multiplication into addition. |
| 8 | **(c)** $(0.5, 0.5)$ | $\frac{e^0}{e^0 + e^0} = \frac{1}{2}$ for each. |
| 9 | **(b)** | Composing linear functions gives a linear function: $W_2(W_1x + b_1) + b_2 = (W_2W_1)x + \dots$ |
| 10 | **(b)** | Income in rupees would dominate every distance; age would be ignored. |

---

## Part B - Conceptual (model answers)

**C1.** Numerically, $-\ln p$ punishes confident mistakes far more than $1 - p$ does: at $p = 0.01$ the log loss is 4.605 while $1 - p$ is only 0.99. Practically, a model's probability for a whole dataset is a product of many small numbers that underflows to 0 in the computer; the sum of logs stays in range.

**C2.** Each data point gives one equation "$wx_i + b = y_i$" but there are only two unknowns. With more equations than unknowns and noisy data, no $(w, b)$ satisfies them all. Least squares chooses the $(w, b)$ that makes the sum of squared errors as small as possible.

**C3.** $\ln$ needs a positive input, so $x - 2 > 0$, i.e. $x > 2$. At $x = 2$, NumPy returns `-inf` (log of 0) with a "divide by zero" warning; at $x = 1$ it returns `nan` (log of a negative number) with an "invalid value" warning.

**C4.** One column is exactly 2.54 times the other, so the columns of $X$ are dependent. Then $X^\top X$ has determinant 0 (singular), and infinitely many weight pairs give the same predictions, so the solver has no unique answer. Drop one of the columns.

**C5.** At the start the model is far from the bottom of the error bowl, so big steps get it there quickly. Near the bottom, big steps would jump over it, so we want small, careful steps. Multiplying by 0.9 each epoch shrinks the step smoothly: 0.1 at epoch 0, about 0.035 at epoch 10, about 0.0005 at epoch 50.

---

## Part C - Coding

**P1.**

```python
def fit_line(p, q):
    (x1, y1), (x2, y2) = p, q
    if x1 == x2:
        raise ValueError("vertical line: x1 == x2, slope is undefined")
    slope = (y2 - y1) / (x2 - x1)
    intercept = y1 - slope * x1
    return slope, intercept

print(fit_line((2, 5), (6, 13)))   # (2.0, 1.0)
```

**P2.**

```python
import numpy as np

x = np.array([0, 1, 2, 3, 4])
y = np.array([1, 3, 7, 9, 11])
X = np.column_stack([x, np.ones_like(x)])
(w, b), *_ = np.linalg.lstsq(X, y, rcond=None)
pred = X @ np.array([w, b])
print(round(w, 2), round(b, 2))        # 2.6 1.0
print(pred)                            # [ 1.   3.6  6.2  8.8 11.4]
print(np.mean((y - pred) ** 2))        # 0.24 (prints 0.2399999999999999)
```

No line has MSE 0: the least-squares line is the line with the *smallest possible* MSE, and its MSE is 0.24, not 0. You can also see it directly: the steps in $y$ are $+2, +4, +2, +2$, not constant, so the points are not on one line.

**P3.**

```python
import numpy as np

def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()

def logsumexp(z):
    z = np.asarray(z, dtype=float)
    m = z.max()
    return m + np.log(np.exp(z - m).sum())

print(softmax([10, 10, 10]))     # [0.33333333 0.33333333 0.33333333]
print(softmax([1000, 0]))        # [1. 0.]
print(logsumexp([0, 0]))         # 0.6931471805599453  = ln 2
print(logsumexp([1000, 1000]))   # 1000.6931471805599 = 1000 + ln 2
```

Subtracting the maximum keeps every exponent at or below 0, so `np.exp` never overflows, and the common factor cancels (softmax) or is added back as $m$ (log-sum-exp).

---

## Part D - Scenarios (model answers)

**S1.** Underflow. Each word probability is below 1, and the product of about a thousand of them becomes smaller than the smallest float64 (about $5 \times 10^{-324}$), so it is stored as exactly 0. Fix: add the log-probabilities of the words instead of multiplying the probabilities, and compare classes by their total log score. Because log only ever increases, the class with the highest log score is also the class with the highest probability.

**S2.** Most likely the features are on very different scales. Area differences are in the hundreds, bedroom differences are 1-3, and metro distances are a few km, so area decides almost everything and the bedroom difference barely counts. Check by computing each feature's contribution $(a_i - b_i)^2$ to the distance for that pair. Fix by scaling all features (min-max or standardisation, fitted on the listings) before computing distances, and consider giving bedrooms more weight or filtering by bedroom count if users care about it most.

---

[Back to Answer Keys](README.md) · [The quiz](../01_Chapter_Quizzes/00_Mathematics_01_Algebra_Quiz.md)
