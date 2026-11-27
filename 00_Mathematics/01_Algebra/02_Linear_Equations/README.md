# Lesson 02 - Linear Equations and Systems

> - **Prerequisites:** [Lesson 01 - Variables, expressions and functions](../01_Variables_and_Functions/README.md)
> - **Notebook:** [02_linear_equations.ipynb](02_linear_equations.ipynb)
> - **Next:** [Lesson 03 - Graphs, coordinates and distance](../03_Graphs_and_Coordinates/README.md)
> - **Time:** about 50 minutes of reading plus 20 minutes in the notebook
> - **Hardware:** any laptop; the notebook runs in a few seconds

---

## 1. Simple Definition

An **equation** says two things are equal, like $3x + 5 = 20$. **Solving** it means finding the value of the unknown that makes it true (here $x = 5$).

A **linear equation** is one where the unknowns are only multiplied by numbers and added: no $x^2$, no $\frac{1}{x}$, no $x \times y$. Its graph is a straight line, which is where the name comes from.

A **system of equations** is several equations that must all be true at the same time. With two unknowns, each equation is a line, and the answer is the point where the lines cross.

In machine learning, **fitting a model** is solving a system with far more equations (one per data point) than unknowns (the parameters). No exact answer exists, so we find the "least wrong" one. That is linear regression.

> **New words**
> - **Unknown:** the number we are trying to find.
> - **Coefficient:** the number multiplying an unknown (the 3 in $3x$).
> - **Solution:** values of the unknowns that make every equation true.
> - **Determinant:** one number computed from the coefficients that tells you whether a system has exactly one solution.
> - **Least squares:** the method that picks the answer with the smallest total squared error.

---

## 2. Why Do We Need It?

- **To find unknown quantities from known facts.** "5 tickets cost Rs 1200; adults pay 300 and children 150. How many of each?" is a system of two linear equations.
- **To find a rule from examples.** Two delivery orders (1 km → Rs 30, 4 km → Rs 90) are two equations; solving them gives the pricing rule $\text{fee} = 20 \cdot \text{km} + 10$.
- **Because ML fitting is equation solving.** Each training example is one equation "prediction = answer". Linear regression solves thousands of these at once in the least-squares sense.
- **To know when a problem has no unique answer.** A zero determinant warns you that your equations repeat information. In ML the same problem appears when two features are copies of each other (collinearity).

---

## 3. Real-World Example

**Cinema tickets.** A family bought 5 tickets for Rs 1200. An adult ticket is Rs 300 and a child ticket is Rs 150.

Let $a$ = adults, $c$ = children:

$$a + c = 5 \qquad 300a + 150c = 1200$$

The notebook solves it two ways (by hand and with `np.linalg.solve`) and both give **3 adults and 2 children**. Check: $3 + 2 = 5$ and $300 \times 3 + 150 \times 2 = 900 + 300 = 1200$.

**The ML version.** Four real delivery orders:

| km | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| fee (Rs) | 32 | 48 | 71 | 89 |

That is four equations $w \cdot \text{km} + b = \text{fee}$ but only two unknowns. The points do not lie on one line (traffic, rounding), so no $(w, b)$ satisfies all four. Least squares gives $w = 19.40$, $b = 11.50$, with errors of $1.1, -2.3, 1.3, -0.1$ and an MSE of $2.05$.

---

## 4. How Does It Work?

**One equation, one unknown** ("keep it balanced"):

1. Move the constant: subtract or add the same number on both sides.
2. Divide both sides by the coefficient.
3. Check by putting the answer back in.

**Two equations, two unknowns** (substitution):

1. Use one equation to write one unknown in terms of the other ($c = 5 - a$).
2. Substitute into the second equation; now it has one unknown. Solve it.
3. Put that value back to get the other unknown.
4. Check in both original equations.

**With a computer:** write the system as a matrix $A$ times the unknowns equals the right-hand side $\mathbf{y}$, and call `np.linalg.solve(A, y)`.

**More equations than unknowns** (the ML case): no exact solution exists, so find the unknowns that make the sum of squared errors smallest: `np.linalg.lstsq(X, y)`.

---

## 5. Visual Explanation

### 5a. Solving an equation = finding where two sides meet

![The line 3x + 5 and the flat line 20 meet at x = 5](images/fig01_one_equation.png)

**What to notice:** the left side $3x + 5$ is a line; the right side $20$ is a flat line. The solution $x = 5$ is the only place where they are equal.

### 5b. A system: each equation is a line

![The lines a + c = 5 and 300a + 150c = 1200 cross at (3, 2)](images/fig02_ticket_system.png)

**What to notice:** every point on the blue line has 5 tickets in total; every point on the orange line costs Rs 1200. Only the crossing point $(3, 2)$ satisfies both.

### 5c. The three possible outcomes

![Lines that cross (one solution), parallel lines (no solution) and the same line twice (infinitely many)](images/fig03_three_cases.png)

| Case | Example | Determinant | `np.linalg.solve` |
|---|---|---|---|
| One solution | $x + y = 5$, $x - y = 1$ | $-2$ | $(3, 2)$ |
| No solution | $x + y = 5$, $2x + 2y = 12$ | $0$ | fails: "Singular matrix" |
| Infinitely many | $x + y = 5$, $2x + 2y = 10$ | $0$ | fails: "Singular matrix" |

**What to notice:** when the determinant is 0, the lines have the same slope. They are either parallel (never meet) or on top of each other (meet everywhere). Either way there is no single answer, and the solver refuses.

### 5d. More equations than unknowns

![Four delivery orders and the least-squares line, with red dashed errors](images/fig04_least_squares.png)

**What to notice:** no straight line passes through all four points. The least-squares line keeps the red gaps small overall. Making one gap 0 would make others bigger.

### 5e. The method as a flow

```mermaid
flowchart TD
    S["Equations"] --> Q{"How many equations<br/>vs unknowns?"}
    Q -- "1 equation, 1 unknown" --> B["Balance: undo operations<br/>on both sides"]
    Q -- "equal number" --> D{"Determinant = 0?"}
    D -- "No" --> U["Exactly one solution<br/>(np.linalg.solve)"]
    D -- "Yes" --> Z["No solution or infinitely many"]
    Q -- "more equations<br/>(ML data)" --> L["No exact solution:<br/>least squares (np.linalg.lstsq)"]
```

---

## 6. Mathematical Understanding

### 6a. One equation

$$3x + 5 = 20 \;\Rightarrow\; 3x = 15 \;\Rightarrow\; x = 5$$

General form: $ax + b = c \Rightarrow x = \frac{c - b}{a}$, as long as $a \ne 0$.

### 6b. A line through two points

For $(x_1, y_1) = (1, 30)$ and $(x_2, y_2) = (4, 90)$:

$$w = \frac{y_2 - y_1}{x_2 - x_1} = \frac{90 - 30}{4 - 1} = 20 \qquad b = y_1 - w x_1 = 30 - 20 = 10$$

So $\text{fee} = 20 \cdot \text{km} + 10$. Check: $20 \times 4 + 10 = 90$.

### 6c. Two equations by substitution

From $a + c = 5$: $c = 5 - a$. Substitute:

$$300a + 150(5 - a) = 1200 \;\Rightarrow\; 150a + 750 = 1200 \;\Rightarrow\; a = 3, \; c = 2$$

### 6d. Matrix form and the determinant

$$\underbrace{\begin{pmatrix} 1 & 1 \\ 300 & 150 \end{pmatrix}}_{A} \begin{pmatrix} a \\ c \end{pmatrix} = \begin{pmatrix} 5 \\ 1200 \end{pmatrix}$$

For a $2 \times 2$ matrix $\begin{pmatrix} p & q \\ r & s \end{pmatrix}$ the determinant is $ps - qr$. Here $1 \times 150 - 1 \times 300 = -150 \ne 0$, so there is exactly one solution.

The general $2 \times 2$ solution (Cramer's rule) divides by the determinant, which is why a zero determinant breaks it:

$$x = \frac{y_1 s - q y_2}{ps - qr} \qquad y = \frac{p y_2 - r y_1}{ps - qr}$$

### 6e. Least squares

With $n$ data points, put each input in a row $[x_i, 1]$ to make the matrix $X$, so that $X \begin{pmatrix} w \\ b \end{pmatrix}$ gives all predictions at once. Least squares chooses $w, b$ to minimise

$$\sum_{i=1}^{n} \big(y_i - (w x_i + b)\big)^2$$

The solution satisfies the **normal equations** $X^\top X \boldsymbol\theta = X^\top \mathbf{y}$, a small $2 \times 2$ system. You will derive them in the Linear Regression lesson; for now `np.linalg.lstsq` solves them.

### 6f. Solved example

*Two phone plans: Plan A costs Rs 100 + Rs 2 per minute; Plan B costs Rs 160 + Rs 1.5 per minute. When do they cost the same?*

$100 + 2m = 160 + 1.5m \Rightarrow 0.5m = 60 \Rightarrow m = 120$ minutes. Both cost $100 + 240 = 340$ rupees. Below 120 minutes Plan A is cheaper; above it, Plan B.

---

## 7. Python Implementation

```python
import numpy as np

# 1. one equation: 3x + 5 = 20
x = (20 - 5) / 3
print(x)                                   # 5.0

# 2. line through two points
w = (90 - 30) / (4 - 1); b = 30 - w * 1
print(w, b)                                # 20.0 10.0

# 3. two equations: a + c = 5, 300a + 150c = 1200
A = np.array([[1, 1], [300, 150]])
y = np.array([5, 1200])
print(np.linalg.solve(A, y))               # [3. 2.]
print(round(np.linalg.det(A), 6))          # -150.0

# 4. singular system: parallel lines
try:
    np.linalg.solve(np.array([[1, 1], [2, 2]]), np.array([5, 12]))
except np.linalg.LinAlgError as err:
    print("fails:", err)                   # Singular matrix

# 5. more equations than unknowns: least squares
km  = np.array([1, 2, 3, 4])
fee = np.array([32, 48, 71, 89])
X = np.column_stack([km, np.ones_like(km)])
(w, b), *_ = np.linalg.lstsq(X, fee, rcond=None)
print(round(w, 2), round(b, 2))            # 19.4 11.5
```

---

## 8. Code Explanation

| Line | What it does |
|---|---|
| `x = (20 - 5) / 3` | The two balancing steps in one line: subtract 5, then divide by 3. |
| `np.array([[1, 1], [300, 150]])` | A $2 \times 2$ matrix. Each inner list is one equation's coefficients. |
| `np.linalg.solve(A, y)` | Solves $A\mathbf{x} = \mathbf{y}$ exactly. Needs a square matrix with a non-zero determinant. |
| `np.linalg.det(A)` | The determinant. Computed with decimals, so it may print `-150.00000000000003`; `round` tidies it. |
| `except np.linalg.LinAlgError` | Catches the error NumPy raises when the matrix is singular (determinant 0). |
| `np.column_stack([km, np.ones_like(km)])` | Builds the $4 \times 2$ matrix $X$ whose rows are `[km, 1]`. The column of ones multiplies $b$. |
| `np.linalg.lstsq(X, fee, rcond=None)` | Least squares: the $(w, b)$ with the smallest sum of squared errors. It returns four things; `(w, b), *_ =` keeps the first and ignores the rest. |

---

## 9. Practical Applications

| Where | The equations | Unknowns |
|---|---|---|
| Shopping and billing puzzles | totals of items and prices | item counts or prices |
| Mixing (chemistry, diets) | amount and concentration constraints | how much of each ingredient |
| Electrical circuits (Kirchhoff's laws) | current and voltage balances | currents in each wire |
| Linear regression | one equation per data point | weights and bias |
| Camera calibration and image stitching in CV | point matches between images | the transform parameters (least squares) |
| GPS positioning | distance to several satellites (made linear) | your position (least squares) |

---

## 10. Advantages and Limitations

| Advantages | Limitations |
|---|---|
| Linear systems have exact, fast solvers | Only works for linear relationships; curves need other methods or transformed features |
| The determinant tells you up front whether a unique answer exists | A determinant *near* 0 makes answers very sensitive to small errors in the data |
| Least squares gives a sensible best answer when data is noisy | Least squares is pulled strongly by outliers, because errors are squared |
| Scales to thousands of unknowns with matrix methods | Building and inverting huge matrices can be slow; gradient descent is used instead at large scale |

---

## 11. Comparison

| | Exact solve (`np.linalg.solve`) | Least squares (`np.linalg.lstsq`) | Gradient descent |
|---|---|---|---|
| Equations vs unknowns | Equal, determinant not 0 | Any; usually more equations | Any |
| Answer | Satisfies every equation | Smallest total squared error | Approaches the least-squares answer step by step |
| Speed | Very fast for small systems | Fast for up to thousands of unknowns | Slower per answer but scales to millions of parameters |
| Used for | Puzzles, circuits | Linear regression, calibration | Neural networks, large models |

| | Substitution | Elimination | Matrix method |
|---|---|---|---|
| Idea | Express one unknown with the other and replace it | Add or subtract equations to cancel an unknown | Write $A\mathbf{x} = \mathbf{y}$ and let the library solve it |
| Best for | Two equations by hand | Two or three equations by hand | Anything larger, and all code |

---

## 12. Interview Questions and Answers

### Beginner

**Q1. What makes an equation linear?**
The unknowns appear only multiplied by numbers and added together, with no powers, products of unknowns, or unknowns inside functions. $3x + 2y = 7$ is linear; $x^2 + y = 7$ and $xy = 7$ are not.

**Q2. How do you solve $3x + 5 = 20$?**
Subtract 5 from both sides to get $3x = 15$, then divide by 3 to get $x = 5$. Check: $3 \times 5 + 5 = 20$.

**Q3. How many points do you need to fix a straight line, and why?**
Two. A line $y = wx + b$ has two unknowns, and each point gives one equation. With $(1, 30)$ and $(4, 90)$ we get $w = 20$, $b = 10$.

**Q4. What does the solution of a system of two linear equations look like on a graph?**
Each equation is a line; the solution is the point where the lines cross. For the cinema problem it is $(3, 2)$.

**Q5. Can a system of linear equations have no solution?**
Yes. If the lines are parallel, like $x + y = 5$ and $2x + 2y = 12$, they never meet.

### Intermediate

**Q6. What is a determinant and what does it tell you?**
A single number computed from a square matrix; for $\begin{pmatrix} p & q \\ r & s \end{pmatrix}$ it is $ps - qr$. If it is not 0, the system has exactly one solution. If it is 0, the system has none or infinitely many.

**Q7. Why does `np.linalg.solve` fail with "Singular matrix"?**
The determinant is 0, so the equations do not pin down a single answer (the rows are multiples of each other). The solver cannot divide by zero.

**Q8. Why can't you fit a line exactly through real data?**
Real measurements contain noise, so the points are not perfectly on one line. With more points than unknowns, the system is "overdetermined" and has no exact solution. Least squares finds the best compromise (MSE 2.05 for the four delivery orders).

**Q9. What is the column of ones in the matrix $X$ for?**
It multiplies the bias $b$. Each row $[x_i, 1]$ times $\begin{pmatrix} w \\ b \end{pmatrix}$ gives $w x_i + b$, so the intercept is handled by the same matrix maths as the slope.

**Q10. What is the difference between "no solution" and "infinitely many solutions" when the determinant is 0?**
It depends on the right-hand side. $2x + 2y = 12$ contradicts $x + y = 5$ (parallel lines), while $2x + 2y = 10$ is the same equation doubled (same line, so every point on it works).

### Advanced

**Q11. Write the normal equations for least squares and say why they work.**
$X^\top X \boldsymbol\theta = X^\top \mathbf{y}$. At the best $\boldsymbol\theta$ the error vector $\mathbf{y} - X\boldsymbol\theta$ is perpendicular to every column of $X$, so $X^\top(\mathbf{y} - X\boldsymbol\theta) = \mathbf{0}$. Rearranging gives the normal equations (derived fully in Linear Regression).

**Q12. Why is a determinant close to 0 a practical problem even if it is not exactly 0?**
The system is "ill-conditioned": the lines are almost parallel, so a tiny change in the data moves the crossing point a long way. In ML this happens with nearly duplicate features and makes weights unstable; regularisation (ridge) is one fix.

**Q13. How does collinearity in features relate to a singular system?**
If one feature is an exact multiple of another (price in rupees and in thousands of rupees), the columns of $X$ are dependent, $X^\top X$ is singular, and infinitely many weight combinations give the same predictions.

**Q14. Why use gradient descent instead of solving the normal equations?**
Forming and solving $X^\top X$ costs roughly the cube of the number of features and needs all data in memory. Gradient descent uses cheap steps, works on mini-batches, and extends to non-linear models such as neural networks, which have no closed-form solution.

**Q15. Least squares squares the errors. What does that do with outliers?**
One point with error 10 contributes 100, as much as a hundred points with error 1, so the line bends towards outliers. Robust alternatives (absolute error, Huber loss) reduce this effect.

### Scenario-based

**S1. Your regression library warns about a singular matrix. What would you check first?**
Duplicate or perfectly related features: the same column twice, a feature plus its scaled copy, or one-hot columns that always add to 1 together with an intercept. Remove the redundant column or use regularisation.

**S2. You have 3 data points and want to fit a model with 10 parameters. What happens?**
There are fewer equations than unknowns, so infinitely many parameter sets fit the data exactly. The model memorises the points and tells you nothing reliable about new data. Get more data or use a simpler model.

**S3. A friend fits a line to 200 points and gets a non-zero error. They think the code is broken. Is it?**
Probably not. With noisy data and more points than unknowns, an exact fit is impossible; the least-squares line has the smallest error possible for a straight line, not zero error.

---

## 13. MCQs

Try all ten before opening the answers.

**1.** What is the solution of $3x + 5 = 20$?
(a) 3 (b) 5 (c) 15 (d) 25/3

**2.** The line through $(1, 30)$ and $(4, 90)$ has slope:
(a) 10 (b) 20 (c) 30 (d) 60

**3.** Which equation is linear?
(a) $x^2 + y = 4$ (b) $xy = 4$ (c) $2x - 7y = 4$ (d) $\frac{1}{x} + y = 4$

**4.** The determinant of $\begin{pmatrix} 1 & 1 \\ 300 & 150 \end{pmatrix}$ is:
(a) 150 (b) -150 (c) 450 (d) 0

**5.** If the determinant of a $2 \times 2$ system is 0, the system has:
(a) exactly one solution (b) no solution or infinitely many (c) two solutions (d) a negative solution

**6.** The lines $x + y = 5$ and $2x + 2y = 12$ are:
(a) crossing at one point (b) parallel (c) the same line (d) perpendicular

**7.** In ML, each training example usually gives:
(a) one equation (b) one unknown (c) a determinant (d) a new model

**8.** With 4 data points and 2 unknowns ($w$, $b$), least squares finds:
(a) the line through all points (b) the line with the smallest sum of squared errors (c) the line through the first two points (d) no answer

**9.** In `np.column_stack([km, np.ones_like(km)])`, the column of ones is there for:
(a) the slope (b) the bias $b$ (c) scaling (d) the error

**10.** Two phone plans: $100 + 2m$ and $160 + 1.5m$. They cost the same at $m =$:
(a) 60 (b) 100 (c) 120 (d) 160

<details>
<summary><b>Answers and explanations</b></summary>

1. **(b) 5.** Subtract 5: $3x = 15$; divide by 3.
2. **(b) 20.** $\frac{90 - 30}{4 - 1} = \frac{60}{3}$.
3. **(c)** Unknowns are only multiplied by numbers and added.
4. **(b) -150.** $1 \times 150 - 1 \times 300$.
5. **(b)** The lines are parallel (none) or identical (infinitely many).
6. **(b)** Dividing the second by 2 gives $x + y = 6$: same slope, different intercept.
7. **(a)** "prediction for this example = its answer".
8. **(b)** No line passes through all four noisy points; least squares minimises the squared gaps.
9. **(b)** Row $[x, 1]$ times $(w, b)$ gives $wx + b$.
10. **(c) 120.** $0.5m = 60$.

</details>

---

## 14. Practice Exercises

1. **By hand:** solve $7x - 4 = 24$. (Answer: $x = 4$.)
2. **Line from points:** find the line through $(2, 11)$ and $(5, 20)$. (Answer: $y = 3x + 5$.)
3. **System:** a shop sells pens at Rs 10 and notebooks at Rs 40. Someone buys 8 items for Rs 170. How many of each? Solve by substitution, then with `np.linalg.solve`. (Answer: 5 pens, 3 notebooks.)
4. **Determinant:** compute the determinant of $\begin{pmatrix} 2 & 4 \\ 1 & 2 \end{pmatrix}$ by hand. What does it tell you? Confirm in NumPy.
5. **Break the solver:** in the notebook, change the second ticket equation so that it becomes a multiple of the first. What error do you get?
6. **Least squares:** add a fifth order (5 km, Rs 120) to the delivery data. How do $w$, $b$ and the MSE change? Then add an outlier (5 km, Rs 300). What happens to the line?
7. **Three unknowns:** solve $x + y + z = 6$, $2x - y + z = 3$, $x + 2y - z = 2$ with NumPy. (Answer: $x = 1, y = 2, z = 3$.)
8. **Think:** describe one everyday situation where two facts let you work out two unknowns.

---

## 15. Quick Revision

- **Linear equation:** unknowns only multiplied by numbers and added. Graph = straight line.
- **Solve one equation** by doing the same operation to both sides: $3x + 5 = 20 \Rightarrow x = 5$.
- **Two points fix a line:** slope $= \frac{y_2 - y_1}{x_2 - x_1}$, then $b = y_1 - w x_1$. $(1, 30), (4, 90) \Rightarrow 20x + 10$.
- **System** = several equations true together; solution = where the lines cross (tickets: 3 adults, 2 children).
- **Three outcomes:** one solution (lines cross), none (parallel), infinitely many (same line).
- **Determinant** $ps - qr$: not 0 → one solution; 0 → singular, `np.linalg.solve` fails.
- **Matrix form** $A\mathbf{x} = \mathbf{y}$; solve with `np.linalg.solve`.
- **ML = more equations than unknowns** → no exact fit → **least squares** (`np.linalg.lstsq`): $w = 19.40$, $b = 11.50$, MSE $2.05$ on the four orders.
- Normal equations: $X^\top X \boldsymbol\theta = X^\top \mathbf{y}$ (Linear Regression lesson).
- Near-zero determinant / duplicate features → unstable answers.

---

## 16. Further Reading

- G. Strang, *Introduction to Linear Algebra*, 5th ed., Wellesley-Cambridge Press, 2016, chapter 2 "Solving Linear Equations". Lectures: [MIT OCW 18.06](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/).
- M. P. Deisenroth, A. A. Faisal, C. S. Ong, *Mathematics for Machine Learning*, section 2.3 "Solving Systems of Linear Equations" and chapter 9 "Linear Regression". Free at [mml-book.github.io](https://mml-book.github.io/).
- NumPy reference: [`numpy.linalg.solve`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html) and [`numpy.linalg.lstsq`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html).
- Khan Academy, *Systems of equations*: [khanacademy.org/math/algebra/x2f8bb11595b61c86:systems-of-equations](https://www.khanacademy.org/math/algebra/x2f8bb11595b61c86:systems-of-equations).

---

[Back to Algebra](../README.md) · [Course home](../../../README.md) · Next: [Lesson 03 - Graphs and coordinates](../03_Graphs_and_Coordinates/README.md)
