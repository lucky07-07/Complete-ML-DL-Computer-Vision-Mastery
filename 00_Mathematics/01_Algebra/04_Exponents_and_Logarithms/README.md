# Lesson 04 - Exponents and Logarithms

> - **Prerequisites:** [Lesson 03 - Graphs, coordinates and distance](../03_Graphs_and_Coordinates/README.md)
> - **Notebook:** [04_exponents_and_logarithms.ipynb](04_exponents_and_logarithms.ipynb)
> - **Next:** [Algebra chapter quiz](../../../08_Quizzes_and_Assessments/01_Chapter_Quizzes/00_Mathematics_01_Algebra_Quiz.md), then [Probability & Statistics](../../02_Probability_Statistics/README.md)
> - **Time:** about 60 minutes of reading plus 20 minutes in the notebook
> - **Hardware:** any laptop; the notebook runs in a few seconds

---

## The idea

An **exponent** says how many times to multiply a number by itself. $2^5 = 2 \times 2 \times 2 \times 2 \times 2 = 32$. The 2 is the **base** and the 5 is the **exponent** (or power).

A **logarithm** answers the reverse question: "how many times must I multiply the base to get this number?" Since $2^5 = 32$, $\log_2 32 = 5$.

So exponents and logarithms **undo each other**, just as multiplying and dividing do.

**Exponential growth** means something is multiplied by the same factor every step (doubling bacteria, compound interest). It starts slowly and then explodes. Logarithms tame such numbers: they turn "multiply" into "add" and huge ranges into small ones.

In machine learning they appear everywhere: the **sigmoid** and **softmax** functions that turn scores into probabilities, the **log loss** that trains classifiers, **learning-rate decay**, and log scales on training plots.

> **New words**
> - **Base:** the number being multiplied repeatedly.
> - **$e$:** a special base, about 2.71828, that appears naturally in growth.
> - **Natural log ($\ln$):** the logarithm with base $e$. In NumPy, `np.log` is the natural log.
> - **Underflow / overflow:** a number too small or too big for the computer to store.

---

## Why it matters

- **To describe growth and decay** correctly. Doubling every hour gives 102,400 after 10 hours, while adding 50 every hour gives only 600 ("Linear vs exponential growth").
- **To turn scores into probabilities.** The sigmoid $\frac{1}{1 + e^{-z}}$ and softmax both use $e^x$, because it is always positive and grows smoothly.
- **To train classifiers.** The log loss $-\ln p$ is tiny when the model is confident and right, and huge when it is confident and wrong.

---

## Example

**Savings.** You put Rs 10,000 in a bank at 8% a year for 10 years.

- Interest added once a year: $10000 \times 1.08^{10} =$ **Rs 21,589.25**.
- Interest added continuously (every instant): $10000 \times e^{0.08 \times 10} =$ **Rs 22,255.41**.

The money more than doubles without anyone adding a rupee, because each year's interest earns interest too. That is exponential growth.

**The ML version: learning-rate decay.** Many training recipes shrink the learning rate exponentially: $\text{lr} = 0.1 \times 0.9^{\text{epoch}}$.

| Epoch | 0 | 1 | 10 | 50 |
|---|---|---|---|---|
| Learning rate | 0.100000 | 0.090000 | 0.034868 | 0.000515 |

Big steps early to move fast, tiny steps late to settle into the bottom of the loss bowl.

---

## Picture it

### Linear vs exponential growth

![Adding 50 per hour vs doubling every hour, over 10 hours](images/fig01_linear_vs_exponential.png)

| Hour | 0 | 1 | 2 | 5 | 10 |
|---|---|---|---|---|---|
| Linear: $100 + 50t$ | 100 | 150 | 200 | 350 | 600 |
| Doubling: $100 \times 2^t$ | 100 | 200 | 400 | 3,200 | 102,400 |

**What to notice:** for the first two hours the two are close. By hour 10, doubling is 170 times larger. Exponential growth always overtakes linear growth eventually.

### Where $e$ comes from

![(1 + 1/n)^n rising towards the dashed line e = 2.71828 as n grows](images/fig02_e_limit.png)

| $n$ (payments per year) | 1 | 2 | 10 | 100 | 1,000 | 1,000,000 |
|---|---|---|---|---|---|---|
| $(1 + \frac{1}{n})^n$ | 2.000000 | 2.250000 | 2.593742 | 2.704814 | 2.716924 | 2.718280 |

**What to notice:** paying interest more often helps, but less and less. The total never passes $e = 2.718282\ldots$

### $e^x$ and $\ln x$ are mirror images

![e^x and ln(x) reflected across the line y = x](images/fig03_exp_log_inverse.png)

**What to notice:** $e^x$ is always above 0 and passes through $(0, 1)$. $\ln x$ only exists for $x > 0$ and passes through $(1, 0)$. Fold the picture along $y = x$ and one lands on the other: they are inverse functions.

### A log axis

![Twenty doublings on a normal axis (early values look like zero) and on a log axis (a straight line)](images/fig04_log_scale.png)

**What to notice:** on a normal axis the first 15 values look like zero. On a log axis every doubling is one equal step up, so the curve becomes a straight line and every value is readable.

### The sigmoid and the log loss

![Left: the S-shaped sigmoid. Right: the log loss -ln(p) shooting up as p approaches 0](images/fig05_sigmoid_and_log_loss.png)

**What to notice:** the sigmoid squeezes any score into a value between 0 and 1, and equals 0.5 at score 0. The log loss is almost 0 when the correct answer gets probability near 1, but climbs steeply as that probability goes towards 0.

---

## The maths

### Exponent rules (checked in the notebook)

| Rule | Example | Result |
|---|---|---|
| $a^m \cdot a^n = a^{m+n}$ | $2^3 \cdot 2^4 = 2^7$ | 128 |
| $(a^m)^n = a^{mn}$ | $(2^3)^2 = 2^6$ | 64 |
| $\frac{a^m}{a^n} = a^{m-n}$ | $\frac{2^5}{2^2} = 2^3$ | 8 |
| $a^0 = 1$ | $5^0$ | 1 |
| $a^{-n} = \frac{1}{a^n}$ | $2^{-3}$ | 0.125 |
| $a^{1/n} = \sqrt[n]{a}$ | $9^{1/2}$, $8^{1/3}$ | 3, 2 |

Why $a^0 = 1$: $\frac{a^3}{a^3} = 1$, and the division rule says it is $a^{3-3} = a^0$.

### Exponential growth and decay

$$N(t) = N_0 \, r^t \qquad \text{or, with } e: \quad N(t) = N_0 \, e^{kt}$$

Growth if $r > 1$ ($k > 0$); decay if $0 < r < 1$ ($k < 0$). Compound interest: $P(1 + \text{rate})^{\text{years}}$; continuous: $P e^{\text{rate} \times \text{years}}$.

### The number $e$

$$e = \lim_{n \to \infty} \left(1 + \frac{1}{n}\right)^n \approx 2.718282$$

What makes $e$ special for ML: the slope of $e^x$ at every point equals $e^x$ itself. That makes its calculus (and gradients) unusually simple (Calculus lessons).

### Logarithms and their rules

$$\log_b x = y \iff b^y = x$$

| Rule | Example (natural log) |
|---|---|
| $\log(ab) = \log a + \log b$ | $\ln 6 = \ln 2 + \ln 3 = 1.791759$ |
| $\log(a^n) = n \log a$ | $\ln(2^{10}) = 10 \ln 2 = 6.931472$ |
| $\log\frac{a}{b} = \log a - \log b$ | |
| $\log_b 1 = 0$, $\log_b b = 1$ | $\ln 1 = 0$, $\ln e = 1$ |
| Change of base: $\log_b x = \frac{\ln x}{\ln b}$ | $\log_2 1000 = \frac{\ln 1000}{\ln 2} = 9.9658$ |

Domain: $\log x$ needs $x > 0$. $\log 0$ is $-\infty$, which is why ML code clips probabilities before taking logs.

### Sigmoid and softmax

$$\sigma(z) = \frac{1}{1 + e^{-z}} \qquad \sigma(-2) = 0.1192, \;\; \sigma(0) = 0.5, \;\; \sigma(2) = 0.8808$$

$$\text{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_j e^{z_j}} \qquad \text{softmax}(2, 1, 0.1) = (0.659, 0.242, 0.099)$$

$e^{z}$ is always positive, so dividing by the total gives numbers between 0 and 1 that add up to 1.

### Log loss (cross-entropy)

If the model gives probability $p$ to the correct answer, the loss is $-\ln p$:

| $p$ | 0.9 | 0.5 | 0.1 | 0.01 |
|---|---|---|---|---|
| $-\ln p$ | 0.105 | 0.693 | 2.303 | 4.605 |

Each time the probability for the right answer drops by a factor of 10, the loss rises by the same amount, $\ln 10 \approx 2.303$.

### Underflow, overflow and the two standard fixes

The smallest positive number a `float64` can hold is about $5 \times 10^{-324}$; the largest is about $1.797 \times 10^{308}$.

- **Underflow:** $0.5^{1000} = 9.33 \times 10^{-302}$ still fits, but $0.5^{2000}$ prints **0.0**. Using logs: $\sum \ln 0.5 = 2000 \times (-0.6931) = -1386.2944$, no problem.
- **Overflow:** $e^{1000}$ is `inf`, and softmax of $(1000, 1001, 1002)$ becomes `[nan nan nan]`. The fix: subtract the largest score first. It does not change the answer, because

$$\frac{e^{z_i - m}}{\sum_j e^{z_j - m}} = \frac{e^{z_i} e^{-m}}{e^{-m} \sum_j e^{z_j}} = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

The stable version gives $(0.09, 0.2447, 0.6652)$, the same as softmax of $(0, 1, 2)$.

### Solved example

*A virus count doubles every 3 hours, starting at 50. When does it pass 10,000?*

$50 \times 2^{t/3} > 10000 \Rightarrow 2^{t/3} > 200 \Rightarrow \frac{t}{3} > \log_2 200 = \frac{\ln 200}{\ln 2} \approx 7.64 \Rightarrow t > 22.9$ hours.

---

## In Python

```python
import numpy as np, math

print(2 ** 10, 2 ** -3, 8 ** (1 / 3))            # 1024 0.125 2.0
print((1 + 1 / 1_000_000) ** 1_000_000, math.e)  # 2.71828... both

print(np.log2(1024), np.log10(1000), np.log(np.e))  # 10.0 3.0 1.0 (np.log is ln)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())                       # subtract the max: no overflow
    return e / e.sum()

print(sigmoid(np.array([-2, 0, 2])))              # [0.1192 0.5    0.8808]
print(softmax([2.0, 1.0, 0.1]))                   # [0.659 0.242 0.099]
print(softmax([1000.0, 1001.0, 1002.0]))          # [0.09   0.2447 0.6652]

for p in (0.9, 0.5, 0.1, 0.01):
    print(p, -np.log(p))                          # 0.105, 0.693, 2.303, 4.605

print(np.prod(np.full(2000, 0.5)))                # 0.0   (underflow)
print(np.sum(np.log(np.full(2000, 0.5))))         # -1386.29... (fine)
```

---

## Interview questions

### Beginner

**Q1. What is an exponent?**
It tells you how many times to multiply the base by itself: $2^5 = 32$. A negative exponent means "one over" ($2^{-3} = \frac{1}{8}$) and exponent 0 gives 1.

**Q2. What is a logarithm?**
The inverse of an exponent: $\log_b x$ is the power you raise $b$ to in order to get $x$. $\log_2 1024 = 10$ because $2^{10} = 1024$.

### Intermediate

**Q3. What does the sigmoid function do, and why is it used?**
$\sigma(z) = \frac{1}{1 + e^{-z}}$ squeezes any real number into the range 0 to 1, with $\sigma(0) = 0.5$. That lets a model's score be read as a probability, as in logistic regression.

**Q4. What does softmax do?**
It turns a list of scores into probabilities that are positive and add up to 1, using $e^{z_i} / \sum_j e^{z_j}$. Scores $(2, 1, 0.1)$ become $(0.659, 0.242, 0.099)$. Larger scores get disproportionately more probability.

### Advanced

**Q5. What is the log-sum-exp trick?**
To compute $\log \sum_j e^{z_j}$ safely, use $m + \log \sum_j e^{z_j - m}$ with $m = \max_j z_j$. It is the same idea as stable softmax and is used inside cross-entropy implementations.

**Q6. Show that subtracting the maximum in softmax does not change the result.**
$\frac{e^{z_i - m}}{\sum_j e^{z_j - m}} = \frac{e^{-m}e^{z_i}}{e^{-m}\sum_j e^{z_j}}$, and the common factor $e^{-m}$ cancels. Choosing $m = \max_j z_j$ keeps every exponent at or below 0, so nothing overflows. On $(1000, 1001, 1002)$ the naive version gives `nan` and the stable one gives $(0.09, 0.2447, 0.6652)$.

### Scenario-based

**S1. Your classifier's loss suddenly becomes `nan` during training. What do you suspect?**
A $\log 0$ or an overflowing $e^x$. Check that the loss uses the library's stable, logits-based cross-entropy rather than `log(softmax(x))` written by hand, check for extremely large scores (lower the learning rate), and look for invalid input values.

**S2. You plot validation loss and it looks flat after epoch 5, but your teammate says it is still improving. How do you settle it?**
Plot it on a log y-axis, or zoom in. Small changes at low loss values are invisible on a linear axis that also has to show the large early values.


---

## Test yourself

Try all six before opening the answers.

**1.** $2^3 \times 2^4$ equals:
(a) $2^{12}$ (b) $2^7$ (c) $4^7$ (d) $2^1$

**2.** $5^0$ equals:
(a) 0 (b) 5 (c) 1 (d) undefined

**3.** $\log_2 1024$ equals:
(a) 512 (b) 10 (c) 2 (d) 1024

**4.** In NumPy, `np.log(np.e)` returns:
(a) 0.434 (b) 2.718 (c) 1.0 (d) 0.0

**5.** $\sigma(0)$, the sigmoid of 0, is:
(a) 0 (b) 1 (c) 0.5 (d) $e$

**6.** Softmax outputs always:
(a) add up to 1 (b) are negative (c) add up to 0 (d) are whole numbers

<details>
<summary><b>Answers and explanations</b></summary>

1. **(b) $2^7$.** Same base: add the exponents (128).
2. **(c) 1.** Any non-zero number to the power 0 is 1.
3. **(b) 10.** $2^{10} = 1024$.
4. **(c) 1.0.** `np.log` is the natural log, and $\ln e = 1$.
5. **(c) 0.5.** $\frac{1}{1 + e^0} = \frac{1}{2}$.
6. **(a)** Each output is $e^{z_i}$ divided by the total of all of them.

</details>

---

## Practice

1. **Rules by hand:** simplify $\frac{3^5 \times 3^2}{3^4}$ and $(10^2)^3$. (Answers: $3^3 = 27$ and $10^6$.)
2. **Logs by hand:** $\log_{10} 0.001$, $\log_2 \frac{1}{8}$, $\ln e^5$. (Answers: −3, −3, 5.) Check with NumPy.
3. **Compound interest:** how much is Rs 50,000 at 6% for 15 years, compounded yearly? Then continuously. Which is larger, and why?
4. **Doubling time:** something grows 7% a year. How many years to double? Use $t = \frac{\ln 2}{\ln 1.07}$. (Answer: about 10.2.) Compare with the "rule of 70": $70 / 7 = 10$.
5. **Sigmoid:** compute $\sigma(5)$ and $\sigma(-5)$. What do they add up to? Prove that $\sigma(z) + \sigma(-z) = 1$ in general.

---

## Quick revision

- $a^n$ = multiply $a$ by itself $n$ times. Rules: $a^m a^n = a^{m+n}$, $(a^m)^n = a^{mn}$, $a^0 = 1$, $a^{-n} = \frac{1}{a^n}$, $a^{1/n} = \sqrt[n]{a}$.
- **Exponential growth** multiplies; it overtakes linear growth (102,400 vs 600 after 10 hours).
- $e \approx 2.718282 = \lim (1 + \frac{1}{n})^n$. Continuous compounding: $Pe^{rt}$.
- $\log_b x = y \iff b^y = x$. **`np.log` is $\ln$** (base $e$).
- Logs turn × into +: $\ln(ab) = \ln a + \ln b$, $\ln a^n = n\ln a$. Change of base $\log_b x = \frac{\ln x}{\ln b}$.
- $\ln x$ needs $x > 0$; clip probabilities before taking logs.
- **Sigmoid** $\frac{1}{1 + e^{-z}}$: (0, 1), $\sigma(0) = 0.5$. **Softmax**: positive, sums to 1.
- **Log loss** $-\ln p$: 0.105 at $p = 0.9$, 4.605 at $p = 0.01$.
- **Underflow:** products of probabilities → 0.0; use sums of logs. **Overflow:** $e^{1000}$ = inf; subtract the max in softmax.
- **Log axes** turn exponential growth into straight lines.

---

## Further reading

- M. P. Deisenroth, A. A. Faisal, C. S. Ong, *Mathematics for Machine Learning*, Cambridge University Press, 2020. Free at [mml-book.github.io](https://mml-book.github.io/).
- I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning*, MIT Press, 2016, section 4.1 "Overflow and Underflow" (the softmax trick). Free at [deeplearningbook.org](https://www.deeplearningbook.org/).
- A. Zhang, Z. C. Lipton, M. Li, A. J. Smola, *Dive into Deep Learning*, section 4.1 "Softmax Regression". Free at [d2l.ai](https://d2l.ai/).

---

[Back to Algebra](../README.md) · [Course home](../../../README.md) · Next: [Algebra chapter quiz](../../../08_Quizzes_and_Assessments/01_Chapter_Quizzes/00_Mathematics_01_Algebra_Quiz.md)
