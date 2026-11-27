# Chapter Quiz - Algebra

> - **Covers:** [01 Variables and functions](../../00_Mathematics/01_Algebra/01_Variables_and_Functions/README.md), [02 Linear equations](../../00_Mathematics/01_Algebra/02_Linear_Equations/README.md), [03 Graphs and coordinates](../../00_Mathematics/01_Algebra/03_Graphs_and_Coordinates/README.md), [04 Exponents and logarithms](../../00_Mathematics/01_Algebra/04_Exponents_and_Logarithms/README.md)
> - **Time:** about 45 minutes. Work on paper first; use Python only for the coding part.
> - **Answers:** in a separate file, [the answer key](../02_Answer_Keys/00_Mathematics_01_Algebra_Answers.md). Finish the whole quiz before opening it.
> - **Pass mark (suggested):** 8/10 on the MCQs and a working solution to at least 2 of the 3 coding tasks.

---

## Part A - Multiple choice (10)

**1.** With $f(x) = 3x - 2$ and $g(x) = x + 4$, what is $f(g(1))$?
(a) 5 (b) 13 (c) 7 (d) 9

**2.** The inverse of $y = 4x - 8$ is:
(a) $x = 4y + 8$ (b) $x = \frac{y + 8}{4}$ (c) $x = \frac{y}{4} - 8$ (d) $x = \frac{y - 8}{4}$

**3.** The line through $(2, 5)$ and $(6, 13)$ is:
(a) $y = 2x + 1$ (b) $y = 3x - 1$ (c) $y = 2x + 5$ (d) $y = \frac{1}{2}x + 4$

**4.** The system $2x + 3y = 7$, $4x + 6y = 14$ has:
(a) exactly one solution (b) no solution (c) infinitely many solutions (d) two solutions

**5.** The distance from $(0, 0)$ to $(6, 8)$ is:
(a) 14 (b) 10 (c) 48 (d) 7

**6.** $\log_{10} 0.01$ equals:
(a) 2 (b) -2 (c) 0.01 (d) -0.01

**7.** $\ln a + \ln b$ equals:
(a) $\ln(a + b)$ (b) $\ln a \cdot \ln b$ (c) $\ln(ab)$ (d) $\ln\frac{a}{b}$

**8.** Softmax of the scores $(0, 0)$ is:
(a) $(0, 0)$ (b) $(1, 1)$ (c) $(0.5, 0.5)$ (d) $(1, 0)$

**9.** A neural network has 5 layers, each computing $Wx + b$, with no activation functions. The whole network is:
(a) a curve with 5 bends (b) a single linear (straight-line) function (c) a sigmoid (d) impossible to compute

**10.** Before using k-nearest neighbours on (age in years, income in rupees), you should:
(a) square both features (b) put both features on comparable scales (c) take the log of age only (d) nothing; k-NN handles units

---

## Part B - Conceptual questions (5)

Answer each in 2-4 sentences.

**C1.** Why does almost every classification loss in ML use $\ln p$ rather than $p$ itself? Give one numerical reason and one practical (computer) reason.

**C2.** Real data never lies exactly on a line. Explain, in terms of equations and unknowns, why "fitting a line" cannot mean "solving the equations exactly", and what least squares does instead.

**C3.** What is the domain of $f(x) = \ln(x - 2)$? What would happen in NumPy if you passed it $x = 2$ or $x = 1$?

**C4.** Two columns in your dataset are "height in cm" and "height in inches". Using the idea of a determinant, explain why a linear-regression solver may complain.

**C5.** Explain to a 10th-grader why an exponentially decaying learning rate ($0.1 \times 0.9^{\text{epoch}}$) is a sensible choice.

---

## Part C - Coding (3)

Use only Python and NumPy.

**P1. A line from two points.** Write `fit_line(p, q)` that takes two points as `(x, y)` tuples and returns `(slope, intercept)`. It must raise a `ValueError` with a clear message for a vertical line. Test it on `(2, 5)` and `(6, 13)`.

**P2. Least squares by hand and by NumPy.** For `x = [0, 1, 2, 3, 4]` and `y = [1, 3, 7, 9, 11]`, find the best line with `np.linalg.lstsq`. Print `w`, `b` (rounded to 2 decimals), the predictions and the MSE. Then answer: is there a line with MSE 0? How do you know?

**P3. Stable softmax and log-sum-exp.** Write `softmax(z)` and `logsumexp(z)` that never overflow. Check:

- `softmax([10, 10, 10])` gives three equal probabilities;
- `softmax([1000, 0])` gives `[1, 0]` (no `nan`);
- `logsumexp([0, 0])` equals $\ln 2$;
- `logsumexp([1000, 1000])` equals $1000 + \ln 2$.

---

## Part D - Scenarios (2)

**S1.** A teammate's spam filter multiplies the probabilities of every word in an email. It works on short emails, but every email longer than about 1,000 words gets a spam score of exactly 0. Diagnose the problem and propose a fix.

**S2.** You are building a "find similar houses" feature. You represent each house by (area in sq ft, bedrooms, distance to metro in km) and use Euclidean distance. A user complains that a 2-bedroom flat is listed as "most similar" to their 4-bedroom house. What is the most likely cause, how would you check it, and how would you fix it?

---

[Back to Chapter Quizzes](README.md) · [Algebra chapter](../../00_Mathematics/01_Algebra/README.md) · [Answer key](../02_Answer_Keys/00_Mathematics_01_Algebra_Answers.md)
