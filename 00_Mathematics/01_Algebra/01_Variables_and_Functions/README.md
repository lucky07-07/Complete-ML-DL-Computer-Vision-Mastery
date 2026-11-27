# Lesson 01 - Variables, Expressions and Functions

> - **Helpful background (optional):** [Lesson 00](../../00_Why_Mathematics/README.md); school arithmetic.
> - **Notebook:** [open the notebook](01_variables_and_functions.ipynb)
> - **Next:** [Lesson 02 - Linear equations and systems](../02_Linear_Equations/README.md)
> - **Time:** about 50 minutes of reading plus 20 minutes in the notebook
> - **Hardware:** any laptop; the notebook runs in a few seconds

---

## The idea

A **variable** is a name that stands for a number, like a labelled box. The label stays the same; the number inside can change. In `bill = 149 + 15 × gb`, the name `gb` is a variable.

An **expression** is a recipe made of numbers, variables and operations, such as `149 + 15 × gb`. It has no `=` sign. Put a number into the variable and the expression gives a value.

A **function** is a machine with a rule. You put an input in, the rule is applied, and exactly one output comes out. We write it as $f(x) = 2x + 3$: "f of x equals two x plus three".

In machine learning, a **model is a function**. The inputs are the features of an example (size of a house, pixels of a photo) and the output is the prediction.

> **New words**
> - **Constant:** a number that does not change, like 149 above.
> - **Input / argument:** the number you put into a function.
> - **Output / value:** the number that comes out.
> - **Domain:** the set of inputs a function is allowed to take.
> - **Composition:** feeding the output of one function into another.

---

## Why it matters

- **To write a rule once and use it for any input.** Without variables you would need a separate calculation for 4 GB, 5 GB, 6 GB and so on. With a variable you write the rule once.
- **Because every ML model is a function.** Linear regression is $\hat{y} = wx + b$. A neural network is a long chain of functions. To read any ML paper you must be able to read function notation.
- **To rearrange formulas.** If you know the rule for Fahrenheit from Celsius, algebra gives you the rule for Celsius from Fahrenheit without memorising a second formula. ML engineers do the same to convert scaled predictions back to real units.

---

## Example

**A mobile data plan.** A plan costs a fixed Rs 149 a month plus Rs 15 for every extra GB you use.

| Piece | Algebra word | Value |
|---|---|---|
| Rs 149 | constant | always 149 |
| Rs 15 per GB | constant (a rate) | always 15 |
| extra GB used | variable | changes every month |
| total bill | output of a function | depends on the GB |

The rule is the function $\text{bill}(g) = 149 + 15g$. The notebook computes it:

- 4 extra GB: $149 + 15 \times 4 = 209$
- 10 extra GB: $149 + 15 \times 10 = 299$

**The ML version.** A house-price model with two inputs: $\text{price}(a, r) = 3000a + 50000r + 200000$, where $a$ is the area in square feet and $r$ is the number of bedrooms. (These weights are made up for illustration. In real ML they would be learned from data.) The notebook gives Rs 39,50,000 for 1200 sq ft with 3 bedrooms and Rs 40,00,000 with 4 bedrooms: one more bedroom adds exactly the weight 50000.

---

## Picture it

### A function is a table and a graph at the same time

![The function f(x) = 2x + 3 drawn as a line, with the six table values as dots](images/fig01_function_table_graph.png)

| $x$ | -2 | -1 | 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|---|
| $f(x) = 2x + 3$ | -1 | 1 | 3 | 5 | 7 | 9 |

**What to notice:** each row of the table is one dot on the graph. The line is what you get when you allow every possible input, not just whole numbers. Every step of 1 to the right goes up by 2 (the number in front of $x$), and the line crosses the vertical axis at 3 (the constant).

### The function machine

```mermaid
flowchart LR
    X["input x = 2"] --> M1["× 2"] --> M2["+ 3"] --> Y["output f(2) = 7"]
    X2["input x = 2"] --> H["h: square"] --> F["f: × 2, then + 3"] --> Y2["f(h(2)) = 11"]
```

**What to notice:** the second row is composition. The output of $h$ (which is 4) becomes the input of $f$. Change the order and you get a different answer (5c).

### Order matters in composition

![f(h(x)) = 2x² + 3 and h(f(x)) = (2x + 3)² are two different curves](images/fig02_composition_order.png)

**What to notice:** $f(h(2)) = 11$ but $h(f(2)) = 49$. "Square, then double and add 3" is not the same as "double and add 3, then square".

### Why neural networks need a bend

![Left: two straight-line layers chained give the single line 6x - 3. Right: putting ReLU between them makes a bend](images/fig03_linear_vs_relu_chain.png)

**What to notice:** on the left, two "layers" $3x + 1$ and $2x - 5$ chained together give exactly $6x - 3$, still a straight line. On the right, the **ReLU** function (keep positive numbers, turn negatives into 0) sits in between, and the graph gets a corner at $x = -\tfrac{1}{3}$. A network with many such bends can approximate curved patterns.

---

## The maths

### Order of operations

$$3 + 4 \times 2 = 3 + 8 = 11 \qquad (3 + 4) \times 2 = 7 \times 2 = 14$$

Two cases surprise people, and Python agrees with the maths in both:

- **Stacked powers go right to left:** $2^{3^2} = 2^{(3^2)} = 2^9 = 512$, not $(2^3)^2 = 64$.
- **A power binds tighter than a minus sign:** $-3^2 = -(3^2) = -9$. To square $-3$ write $(-3)^2 = 9$.

### Rearranging a formula

Start from $F = \tfrac{9}{5}C + 32$. To get $C$ alone, undo each operation in reverse order, on both sides:

$$F - 32 = \tfrac{9}{5}C \quad\Rightarrow\quad \tfrac{5}{9}(F - 32) = C$$

Check with numbers: $C = 37 \Rightarrow F = \tfrac{9}{5} \times 37 + 32 = 66.6 + 32 = 98.6$, and back: $\tfrac{5}{9}(98.6 - 32) = \tfrac{5}{9} \times 66.6 = 37$.

### Function notation

$f(x) = 2x + 3$ means: whatever is inside the brackets replaces $x$ everywhere on the right.

$$f(4) = 2(4) + 3 = 11 \qquad f(a + 1) = 2(a + 1) + 3 = 2a + 5$$

A function can take several inputs: $\text{price}(a, r) = 3000a + 50000r + 200000$. In ML we usually collect the inputs into one list called a **feature vector** $\mathbf{x} = (x_1, x_2, \dots)$ and write $\hat{y} = f(\mathbf{x})$.

### Domain

| Function | Not allowed | Why |
|---|---|---|
| $\frac{1}{x}$ | $x = 0$ | nothing multiplied by 0 gives 1 |
| $\sqrt{x}$ | $x < 0$ | no real number squared is negative |
| $\log x$ | $x \le 0$ | lesson 04 |

### Composition and why straight lines stay straight

$(f \circ h)(x) = f(h(x))$. Chain two straight-line functions $\ell_1(x) = 3x + 1$ and $\ell_2(z) = 2z - 5$:

$$\ell_2(\ell_1(x)) = 2(3x + 1) - 5 = 6x + 2 - 5 = 6x - 3$$

In general $a_2(a_1x + b_1) + b_2 = (a_2a_1)x + (a_2b_1 + b_2)$: a straight line again, with slope $a_2a_1$. However many straight-line layers you stack, the result is one straight line.

With ReLU, $\text{ReLU}(z) = \max(0, z)$, in between:

$$\ell_2(\text{ReLU}(3x + 1)) = \begin{cases} 2(3x + 1) - 5 = 6x - 3 & \text{if } x \ge -\tfrac{1}{3} \\ 2(0) - 5 = -5 & \text{if } x < -\tfrac{1}{3} \end{cases}$$

Two pieces joined at a corner: a shape no single straight line can make.

### The inverse function

The **inverse** $f^{-1}$ undoes $f$: $f^{-1}(f(x)) = x$. For $f(x) = 2x + 3$, undo "+3" then undo "×2":

$$f^{-1}(y) = \frac{y - 3}{2}$$

Check: $f(5) = 13$ and $f^{-1}(13) = \frac{10}{2} = 5$. Not every function has an inverse: $h(x) = x^2$ sends both $2$ and $-2$ to $4$, so from $4$ alone you cannot tell which input it came from.

### Solved example

*A taxi charges Rs 50 to start plus Rs 12 per km. Write the fare as a function, find the fare for 8 km, and find the distance for a Rs 230 fare.*

1. $\text{fare}(d) = 50 + 12d$
2. $\text{fare}(8) = 50 + 96 = 146$
3. $230 = 50 + 12d \Rightarrow 180 = 12d \Rightarrow d = 15$ km. (This is the inverse function: $d = \frac{\text{fare} - 50}{12}$.)

---

## In Python

```python
import numpy as np

# variables and an expression
base_price, price_per_gb = 149, 15
extra_gb = 4
print(base_price + price_per_gb * extra_gb)          # 209

# a function, used on one number and on a whole array
def f(x):
    return 2 * x + 3

print(f(2))                                          # 7
print(f(np.array([-2, -1, 0, 1, 2, 3])))             # [-1  1  3  5  7  9]

# composition: order matters
def h(x):
    return x ** 2

print(f(h(2)), h(f(2)))                              # 11 49

# chaining straight lines vs putting ReLU in between
def layer1(x): return 3 * x + 1
def layer2(x): return 2 * x - 5
def relu(z):   return np.maximum(0, z)

x = np.arange(-3, 4)
print(layer2(layer1(x)))                             # [-21 -15  -9  -3   3   9  15] = 6x - 3
print(layer2(relu(layer1(x))))                       # [ -5  -5  -5  -3   3   9  15]

# inverse
def f_inverse(y):
    return (y - 3) / 2

print(f_inverse(f(5)))                               # 5.0
```

The notebook adds the order-of-operations checks, the temperature rearrangement, the domain errors and all three figures.

---

## Interview questions

### Beginner

**Q1. What is the difference between a variable and a constant?**
A variable is a name whose value can change, like the GB used each month. A constant keeps the same value, like the Rs 149 base price. In ML, inputs (features) change from example to example, while the learned weights are fixed once training ends.

**Q2. What is a function?**
A rule that takes an input and gives exactly one output. $f(x) = 2x + 3$ gives $f(2) = 7$. In ML the model is a function from features to a prediction.

### Intermediate

**Q3. Is $f(h(x))$ the same as $h(f(x))$?**
Usually not. With the same functions, $f(h(2)) = 11$ but $h(f(2)) = (7)^2 = 49$. In a neural network, the order of layers matters for the same reason.

**Q4. Why does a neural network need activation functions?**
Without them each layer is a straight-line function, and chaining straight-line functions gives another straight-line function: $2(3x + 1) - 5 = 6x - 3$. The whole network would be no more powerful than one layer. A non-linear activation such as ReLU adds bends, so many layers can model curved patterns.

### Advanced

**Q5. Prove that composing two linear (straight-line) functions gives a linear function.**
Let $\ell_1(x) = a_1x + b_1$ and $\ell_2(z) = a_2z + b_2$. Then $\ell_2(\ell_1(x)) = a_2(a_1x + b_1) + b_2 = (a_2a_1)x + (a_2b_1 + b_2)$, which has the form $ax + b$. The same holds with matrices: $W_2(W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 = (W_2W_1)\mathbf{x} + (W_2\mathbf{b}_1 + \mathbf{b}_2)$.

**Q6. Where is the corner in $\ell_2(\text{ReLU}(3x + 1))$ with $\ell_2(z) = 2z - 5$, and what is the function on each side?**
ReLU switches where $3x + 1 = 0$, so at $x = -\tfrac{1}{3}$. For $x \ge -\tfrac{1}{3}$ the function is $6x - 3$; for $x < -\tfrac{1}{3}$ ReLU outputs 0 and the result is the constant $-5$. The notebook prints $-5, -5, -5, -3, 3, 9, 15$ for $x = -3 \dots 3$.

### Scenario-based

**S1. Your converted temperatures fail an equality test (`converted == 98.6`) even though they print as 98.60. What is wrong?**
Floating-point rounding: the stored value is `98.60000000000001`. Printing with 2 decimals hides it. Use `np.isclose(converted, 98.6)` or round explicitly before comparing.

**S2. A teammate builds a 10-layer network with no activation functions and is surprised it does no better than linear regression. What do you tell them?**
Ten straight-line layers chained together are mathematically one straight-line function (Q5). Add a non-linear activation such as ReLU between the layers.


---

## Test yourself

Try all six before opening the answers.

**1.** What is the value of $3 + 4 \times 2$?
(a) 14 (b) 11 (c) 10 (d) 24

**2.** In Python, what does `2 ** 3 ** 2` print?
(a) 64 (b) 512 (c) 36 (d) 12

**3.** For $f(x) = 2x + 3$, what is $f(-2)$?
(a) -1 (b) 7 (c) -7 (d) 1

**4.** With $h(x) = x^2$ and $f(x) = 2x + 3$, what is $h(f(2))$?
(a) 11 (b) 14 (c) 49 (d) 19

**5.** Which input is outside the domain of $\frac{1}{x}$?
(a) -1 (b) 0.1 (c) 0 (d) 100

**6.** Chaining $3x + 1$ and then $2z - 5$ gives:
(a) $6x - 3$ (b) $5x - 4$ (c) $6x + 1$ (d) a curve

<details>
<summary><b>Answers and explanations</b></summary>

1. **(b) 11.** Multiply first: $4 \times 2 = 8$, then $3 + 8 = 11$.
2. **(b) 512.** Powers are evaluated right to left: $2^{(3^2)} = 2^9 = 512$.
3. **(a) -1.** $2(-2) + 3 = -4 + 3 = -1$.
4. **(c) 49.** $f(2) = 7$ first, then $h(7) = 49$. (11 is $f(h(2))$, the other order.)
5. **(c) 0.** Division by zero has no answer.
6. **(a) $6x - 3$.** $2(3x + 1) - 5 = 6x + 2 - 5$.

</details>

---

## Practice

1. **By hand:** evaluate $5 - 2 \times 3^2$ and $(5 - 2) \times 3^2$. (Answers: $-13$ and $27$.) Then check both in Python.
2. **Write a function** `bill(units)` for an electricity tariff of Rs 50 fixed charge plus Rs 6.5 per unit. What is the bill for 120 units? (Answer: 830.) Write its inverse and check that `bill_inverse(830)` gives 120.
3. **Rearrange:** the area of a circle is $A = \pi r^2$. Write $r$ in terms of $A$. What does the domain say about $A$?
4. **Composition:** with $f(x) = x + 1$ and $g(x) = 3x$, compute $f(g(2))$ and $g(f(2))$. (Answers: 7 and 9.) Why are they different?
5. **Linear chain:** in the notebook, change `layer1` to `-2 * x + 4` and `layer2` to `0.5 * x + 1`. Predict the combined line by hand before running. (Answer: $-x + 3$.)

---

## Quick revision

- **Variable** = named box whose value can change. **Constant** = fixed number.
- **Expression** has no `=`; you evaluate it. **Equation** has `=`; you solve it.
- Order: **brackets → powers → × ÷ → + −**. In Python `2 ** 3 ** 2 = 512` and `-3 ** 2 = -9`.
- **Rearrange** by undoing operations in reverse order, the same on both sides: $F = \tfrac{9}{5}C + 32 \Leftrightarrow C = \tfrac{5}{9}(F - 32)$.
- **Function** $f(x)$: one input → exactly one output. A table, a graph and a formula are three views of the same function.
- A **model is a function** from features to a prediction.
- **Domain:** $\frac{1}{x}$ needs $x \ne 0$; $\sqrt{x}$ needs $x \ge 0$; $\log x$ needs $x > 0$.
- **Composition** $f(h(x))$: inside first. Order matters ($11$ vs $49$).
- Chaining straight lines gives a straight line ($6x - 3$). **ReLU** between them adds a corner, which is why networks need activations.
- **Inverse** $f^{-1}$ undoes $f$: for $2x + 3$ it is $\frac{y - 3}{2}$.
- Never compare decimals with `==`; use `np.isclose`.

---

## Further reading

- M. P. Deisenroth, A. A. Faisal, C. S. Ong, *Mathematics for Machine Learning*, Cambridge University Press, 2020. Free at [mml-book.github.io](https://mml-book.github.io/).
- Khan Academy, *Algebra 1* (variables, expressions, functions): [khanacademy.org/math/algebra](https://www.khanacademy.org/math/algebra).
- Python documentation, *Operator precedence*: [docs.python.org/3/reference/expressions.html#operator-precedence](https://docs.python.org/3/reference/expressions.html#operator-precedence).

---

[Back to Algebra](../README.md) · [Course home](../../../README.md) · Next: [Lesson 02 - Linear equations](../02_Linear_Equations/README.md)
