# Lesson 01 - Variables, Expressions and Functions

> - **Prerequisites:** [Lesson 00](../../00_Why_Mathematics/README.md); school arithmetic.
> - **Notebook:** [01_variables_and_functions.ipynb](01_variables_and_functions.ipynb)
> - **Next:** [Lesson 02 - Linear equations and systems](../02_Linear_Equations/README.md)
> - **Time:** about 50 minutes of reading plus 20 minutes in the notebook
> - **Hardware:** any laptop; the notebook runs in a few seconds

---

## 1. Simple Definition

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

## 2. Why Do We Need It?

- **To write a rule once and use it for any input.** Without variables you would need a separate calculation for 4 GB, 5 GB, 6 GB and so on. With a variable you write the rule once.
- **Because every ML model is a function.** Linear regression is $\hat{y} = wx + b$. A neural network is a long chain of functions. To read any ML paper you must be able to read function notation.
- **To rearrange formulas.** If you know the rule for Fahrenheit from Celsius, algebra gives you the rule for Celsius from Fahrenheit without memorising a second formula. ML engineers do the same to convert scaled predictions back to real units.
- **To know where a rule breaks.** $\frac{1}{x}$ fails at $x = 0$ and $\log(x)$ fails at $x \le 0$. Real training code crashes on exactly these cases (lesson 04).
- **To understand why neural networks need activation functions.** Chaining straight-line functions only ever gives another straight line (section 5c). This one algebra fact explains a design choice in every deep network.

---

## 3. Real-World Example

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

## 4. How Does It Work?

1. **Name the unknown or changing quantity.** Pick a letter: $x$, $g$, $a$. Say in words what it means and its unit.
2. **Write the expression.** Build it from numbers, the variable and operations.
3. **Evaluate it in the right order.** Brackets → powers → multiply/divide → add/subtract (BODMAS or PEMDAS).
4. **Wrap it as a function** if you will use it many times: $f(x) = \text{expression}$.
5. **Check the domain.** Is there an input where the rule breaks (dividing by 0, square root of a negative number, log of 0)?
6. **Rearrange when needed.** To solve for another quantity, undo the operations in reverse order, doing the same thing to both sides.
7. **Chain functions** when one output becomes the next input: $f(h(x))$. Apply the inside one first.

---

## 5. Visual Explanation

### 5a. A function is a table and a graph at the same time

![The function f(x) = 2x + 3 drawn as a line, with the six table values as dots](images/fig01_function_table_graph.png)

| $x$ | -2 | -1 | 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|---|
| $f(x) = 2x + 3$ | -1 | 1 | 3 | 5 | 7 | 9 |

**What to notice:** each row of the table is one dot on the graph. The line is what you get when you allow every possible input, not just whole numbers. Every step of 1 to the right goes up by 2 (the number in front of $x$), and the line crosses the vertical axis at 3 (the constant).

### 5b. The function machine

```mermaid
flowchart LR
    X["input x = 2"] --> M1["× 2"] --> M2["+ 3"] --> Y["output f(2) = 7"]
    X2["input x = 2"] --> H["h: square"] --> F["f: × 2, then + 3"] --> Y2["f(h(2)) = 11"]
```

**What to notice:** the second row is composition. The output of $h$ (which is 4) becomes the input of $f$. Change the order and you get a different answer (5c).

### 5c. Order matters in composition

![f(h(x)) = 2x² + 3 and h(f(x)) = (2x + 3)² are two different curves](images/fig02_composition_order.png)

**What to notice:** $f(h(2)) = 11$ but $h(f(2)) = 49$. "Square, then double and add 3" is not the same as "double and add 3, then square".

### 5d. Why neural networks need a bend

![Left: two straight-line layers chained give the single line 6x - 3. Right: putting ReLU between them makes a bend](images/fig03_linear_vs_relu_chain.png)

**What to notice:** on the left, two "layers" $3x + 1$ and $2x - 5$ chained together give exactly $6x - 3$, still a straight line. On the right, the **ReLU** function (keep positive numbers, turn negatives into 0) sits in between, and the graph gets a corner at $x = -\tfrac{1}{3}$. A network with many such bends can approximate curved patterns.

---

## 6. Mathematical Understanding

### 6a. Order of operations

$$3 + 4 \times 2 = 3 + 8 = 11 \qquad (3 + 4) \times 2 = 7 \times 2 = 14$$

Two cases surprise people, and Python agrees with the maths in both:

- **Stacked powers go right to left:** $2^{3^2} = 2^{(3^2)} = 2^9 = 512$, not $(2^3)^2 = 64$.
- **A power binds tighter than a minus sign:** $-3^2 = -(3^2) = -9$. To square $-3$ write $(-3)^2 = 9$.

### 6b. Rearranging a formula

Start from $F = \tfrac{9}{5}C + 32$. To get $C$ alone, undo each operation in reverse order, on both sides:

$$F - 32 = \tfrac{9}{5}C \quad\Rightarrow\quad \tfrac{5}{9}(F - 32) = C$$

Check with numbers: $C = 37 \Rightarrow F = \tfrac{9}{5} \times 37 + 32 = 66.6 + 32 = 98.6$, and back: $\tfrac{5}{9}(98.6 - 32) = \tfrac{5}{9} \times 66.6 = 37$.

### 6c. Function notation

$f(x) = 2x + 3$ means: whatever is inside the brackets replaces $x$ everywhere on the right.

$$f(4) = 2(4) + 3 = 11 \qquad f(a + 1) = 2(a + 1) + 3 = 2a + 5$$

A function can take several inputs: $\text{price}(a, r) = 3000a + 50000r + 200000$. In ML we usually collect the inputs into one list called a **feature vector** $\mathbf{x} = (x_1, x_2, \dots)$ and write $\hat{y} = f(\mathbf{x})$.

### 6d. Domain

| Function | Not allowed | Why |
|---|---|---|
| $\frac{1}{x}$ | $x = 0$ | nothing multiplied by 0 gives 1 |
| $\sqrt{x}$ | $x < 0$ | no real number squared is negative |
| $\log x$ | $x \le 0$ | lesson 04 |

### 6e. Composition and why straight lines stay straight

$(f \circ h)(x) = f(h(x))$. Chain two straight-line functions $\ell_1(x) = 3x + 1$ and $\ell_2(z) = 2z - 5$:

$$\ell_2(\ell_1(x)) = 2(3x + 1) - 5 = 6x + 2 - 5 = 6x - 3$$

In general $a_2(a_1x + b_1) + b_2 = (a_2a_1)x + (a_2b_1 + b_2)$: a straight line again, with slope $a_2a_1$. However many straight-line layers you stack, the result is one straight line.

With ReLU, $\text{ReLU}(z) = \max(0, z)$, in between:

$$\ell_2(\text{ReLU}(3x + 1)) = \begin{cases} 2(3x + 1) - 5 = 6x - 3 & \text{if } x \ge -\tfrac{1}{3} \\ 2(0) - 5 = -5 & \text{if } x < -\tfrac{1}{3} \end{cases}$$

Two pieces joined at a corner: a shape no single straight line can make.

### 6f. The inverse function

The **inverse** $f^{-1}$ undoes $f$: $f^{-1}(f(x)) = x$. For $f(x) = 2x + 3$, undo "+3" then undo "×2":

$$f^{-1}(y) = \frac{y - 3}{2}$$

Check: $f(5) = 13$ and $f^{-1}(13) = \frac{10}{2} = 5$. Not every function has an inverse: $h(x) = x^2$ sends both $2$ and $-2$ to $4$, so from $4$ alone you cannot tell which input it came from.

### 6g. Solved example

*A taxi charges Rs 50 to start plus Rs 12 per km. Write the fare as a function, find the fare for 8 km, and find the distance for a Rs 230 fare.*

1. $\text{fare}(d) = 50 + 12d$
2. $\text{fare}(8) = 50 + 96 = 146$
3. $230 = 50 + 12d \Rightarrow 180 = 12d \Rightarrow d = 15$ km. (This is the inverse function: $d = \frac{\text{fare} - 50}{12}$.)

---

## 7. Python Implementation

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

## 8. Code Explanation

| Line | What it does |
|---|---|
| `base_price, price_per_gb = 149, 15` | Creates two variables in one line. Python matches them up left to right. |
| `def f(x):` | Defines a function named `f` with one input called `x`. |
| `return 2 * x + 3` | The rule. `*` is multiply. Python applies multiply before add, as in maths. |
| `f(np.array([...]))` | Because NumPy arrays do maths element by element, one call computes all six outputs. This is how ML code predicts for thousands of examples at once. |
| `x ** 2` | `**` is "to the power of". `^` in Python is something else (bitwise XOR), a common beginner bug. |
| `f(h(2))` | Python evaluates the inside call first: `h(2)` is 4, then `f(4)` is 11. |
| `np.maximum(0, z)` | Compares 0 with every element of `z` and keeps the larger: negatives become 0. This is ReLU. |
| `np.arange(-3, 4)` | The whole numbers from -3 up to *but not including* 4. |
| `(y - 3) / 2` | `/` always gives a decimal in Python 3, which is why the inverse prints `5.0`, not `5`. |

Two traps the notebook shows:

- `-3 ** 2` is `-9` in Python, because the power is done before the minus sign.
- `9 / 5 * 37 + 32` prints `98.60000000000001`, not `98.6`. Most decimals cannot be stored exactly in binary, so tiny errors appear. Compare decimals with `np.isclose(a, b)`, never with `==`.

---

## 9. Practical Applications

| Where | The function | Inputs (variables) | Output |
|---|---|---|---|
| Phone and electricity bills | $149 + 15g$ | units used | amount to pay |
| Unit conversion in data cleaning | $\tfrac{5}{9}(F - 32)$ | a temperature column | the same column in °C |
| Linear regression | $\hat{y} = w_1x_1 + w_2x_2 + b$ | features of one example | a predicted number |
| Neural network layer | $\text{ReLU}(wx + b)$ | the previous layer's outputs | the next layer's inputs |
| Feature scaling | $z = \frac{x - \mu}{\sigma}$ and its inverse $x = \sigma z + \mu$ | raw values | scaled values, and back |
| Image brightness | $\text{new} = \min(255, \text{pixel} + 40)$ | each pixel | the brighter pixel |

---

## 10. Advantages and Limitations

Of describing things as functions:

| Advantages | Limitations |
|---|---|
| One rule covers every input, including ones never seen before | A function only gives one output per input; real data has noise, so the same input can come with different answers |
| Easy to compute for millions of inputs at once (NumPy, GPUs) | Some functions break on certain inputs (domain): divide by 0, log of 0 |
| Functions can be chained to build complex models from simple pieces | Chaining only straight-line functions never gives a curve |
| Rearranging gives inverse rules for free | Not every function has an inverse ($x^2$ does not, over all numbers) |
| Hand-written weights are easy to read | Real weights must be learned from data; hand-picked ones (like our house rule) are guesses |

---

## 11. Comparison

| | Expression | Equation | Function |
|---|---|---|---|
| Example | $2x + 3$ | $2x + 3 = 11$ | $f(x) = 2x + 3$ |
| Has `=`? | No | Yes | Yes, as a definition |
| What you do with it | Evaluate it for a value of $x$ | Solve it: find the $x$ that makes it true ($x = 4$) | Use it for any input, graph it, chain it |
| In ML | The right-hand side of a model | Fitting conditions (lesson 02) | The model itself |

| | Straight-line (linear) function | Non-linear function |
|---|---|---|
| Graph | A straight line | Curves or corners |
| Examples | $2x + 3$, $6x - 3$ | $x^2$, $\text{ReLU}(x)$, $e^x$ |
| Chaining two of them | Still a straight line | Can create new shapes |
| In ML | Linear regression, one layer's weighted sum | Activation functions |

---

## 12. Interview Questions and Answers

### Beginner

**Q1. What is the difference between a variable and a constant?**
A variable is a name whose value can change, like the GB used each month. A constant keeps the same value, like the Rs 149 base price. In ML, inputs (features) change from example to example, while the learned weights are fixed once training ends.

**Q2. What is a function?**
A rule that takes an input and gives exactly one output. $f(x) = 2x + 3$ gives $f(2) = 7$. In ML the model is a function from features to a prediction.

**Q3. What is the difference between an expression and an equation?**
An expression, like $2x + 3$, has no equals sign; you evaluate it. An equation, like $2x + 3 = 11$, states that two things are equal; you solve it to find $x = 4$.

**Q4. What is the domain of a function?**
The set of inputs where it gives a valid answer. $\frac{1}{x}$ is not defined at 0, and $\sqrt{x}$ has no real answer for negative numbers.

**Q5. What does $f(h(x))$ mean?**
Composition: first compute $h(x)$, then use that result as the input of $f$. With $h(x) = x^2$ and $f(x) = 2x + 3$, $f(h(2)) = f(4) = 11$.

### Intermediate

**Q6. Is $f(h(x))$ the same as $h(f(x))$?**
Usually not. With the same functions, $f(h(2)) = 11$ but $h(f(2)) = (7)^2 = 49$. In a neural network, the order of layers matters for the same reason.

**Q7. Why does a neural network need activation functions?**
Without them each layer is a straight-line function, and chaining straight-line functions gives another straight-line function: $2(3x + 1) - 5 = 6x - 3$. The whole network would be no more powerful than one layer. A non-linear activation such as ReLU adds bends, so many layers can model curved patterns.

**Q8. How do you find the inverse of $f(x) = 2x + 3$?**
Write $y = 2x + 3$ and solve for $x$: $x = \frac{y - 3}{2}$. So $f^{-1}(y) = \frac{y - 3}{2}$. Check: $f(5) = 13$ and $f^{-1}(13) = 5$.

**Q9. In Python, why is `-3 ** 2` equal to `-9`?**
The power operator binds tighter than the minus sign, so Python computes $-(3^2)$. Write `(-3) ** 2` to get 9. Maths notation follows the same convention.

**Q10. Why might `0.1 + 0.2 == 0.3` be `False` in Python?**
Most decimals cannot be stored exactly in binary, so small rounding errors appear (the notebook's 37 °C converts to `98.60000000000001`). Compare decimals with a tolerance, for example `np.isclose`, instead of `==`.

### Advanced

**Q11. Prove that composing two linear (straight-line) functions gives a linear function.**
Let $\ell_1(x) = a_1x + b_1$ and $\ell_2(z) = a_2z + b_2$. Then $\ell_2(\ell_1(x)) = a_2(a_1x + b_1) + b_2 = (a_2a_1)x + (a_2b_1 + b_2)$, which has the form $ax + b$. The same holds with matrices: $W_2(W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 = (W_2W_1)\mathbf{x} + (W_2\mathbf{b}_1 + \mathbf{b}_2)$.

**Q12. Where is the corner in $\ell_2(\text{ReLU}(3x + 1))$ with $\ell_2(z) = 2z - 5$, and what is the function on each side?**
ReLU switches where $3x + 1 = 0$, so at $x = -\tfrac{1}{3}$. For $x \ge -\tfrac{1}{3}$ the function is $6x - 3$; for $x < -\tfrac{1}{3}$ ReLU outputs 0 and the result is the constant $-5$. The notebook prints $-5, -5, -5, -3, 3, 9, 15$ for $x = -3 \dots 3$.

**Q13. When does a function have an inverse?**
When every output comes from exactly one input (the function is one-to-one). $2x + 3$ qualifies. $x^2$ does not over all real numbers, because $2$ and $-2$ both give $4$; restricting the domain to $x \ge 0$ makes $\sqrt{y}$ its inverse.

**Q14. A model is trained on standardised targets $z = \frac{y - \mu}{\sigma}$. How do you report its predictions in real units?**
Apply the inverse function: $y = \sigma z + \mu$, using the $\mu$ and $\sigma$ computed on the training data. Forgetting this gives predictions on the wrong scale.

**Q15. Why are functions with several inputs usually written with one vector argument in ML?**
Writing $f(\mathbf{x})$ with $\mathbf{x} = (x_1, \dots, x_n)$ keeps the notation the same whatever the number of features, and the weighted sum becomes one dot product $\mathbf{w} \cdot \mathbf{x} + b$, which libraries compute efficiently for many examples at once (Linear Algebra lessons).

### Scenario-based

**S1. Your converted temperatures fail an equality test (`converted == 98.6`) even though they print as 98.60. What is wrong?**
Floating-point rounding: the stored value is `98.60000000000001`. Printing with 2 decimals hides it. Use `np.isclose(converted, 98.6)` or round explicitly before comparing.

**S2. A teammate builds a 10-layer network with no activation functions and is surprised it does no better than linear regression. What do you tell them?**
Ten straight-line layers chained together are mathematically one straight-line function (Q11). Add a non-linear activation such as ReLU between the layers.

**S3. Your training script crashes with "division by zero" on some rows when computing price per square foot. How do you handle it?**
That is a domain problem: some rows have area 0, which is probably a data error. Find those rows, decide whether to drop or fix them, and add a check so the function never receives an input outside its domain.

---

## 13. MCQs

Try all ten before opening the answers.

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

**7.** What does ReLU do to the input $-4$?
(a) returns 4 (b) returns -4 (c) returns 0 (d) raises an error

**8.** The inverse of $f(x) = 2x + 3$ is:
(a) $2y - 3$ (b) $\frac{y - 3}{2}$ (c) $\frac{y}{2} - 3$ (d) $\frac{1}{2x + 3}$

**9.** Rearranging $F = \tfrac{9}{5}C + 32$ for $C$ gives:
(a) $\tfrac{5}{9}F - 32$ (b) $\tfrac{9}{5}(F - 32)$ (c) $\tfrac{5}{9}(F - 32)$ (d) $F - \tfrac{9}{5} \cdot 32$

**10.** In ML, the "model" is best described as:
(a) the dataset (b) a function from inputs to predictions (c) the error (d) a single number

<details>
<summary><b>Answers and explanations</b></summary>

1. **(b) 11.** Multiply first: $4 \times 2 = 8$, then $3 + 8 = 11$.
2. **(b) 512.** Powers are evaluated right to left: $2^{(3^2)} = 2^9 = 512$.
3. **(a) -1.** $2(-2) + 3 = -4 + 3 = -1$.
4. **(c) 49.** $f(2) = 7$ first, then $h(7) = 49$. (11 is $f(h(2))$, the other order.)
5. **(c) 0.** Division by zero has no answer.
6. **(a) $6x - 3$.** $2(3x + 1) - 5 = 6x + 2 - 5$.
7. **(c) 0.** ReLU keeps positive numbers and replaces negatives with 0.
8. **(b)** Undo "+3", then undo "×2": $\frac{y - 3}{2}$.
9. **(c)** Subtract 32 from both sides, then multiply both sides by $\tfrac{5}{9}$.
10. **(b)** The model is the rule (function); the data is used to learn its weights.

</details>

---

## 14. Practice Exercises

1. **By hand:** evaluate $5 - 2 \times 3^2$ and $(5 - 2) \times 3^2$. (Answers: $-13$ and $27$.) Then check both in Python.
2. **Write a function** `bill(units)` for an electricity tariff of Rs 50 fixed charge plus Rs 6.5 per unit. What is the bill for 120 units? (Answer: 830.) Write its inverse and check that `bill_inverse(830)` gives 120.
3. **Rearrange:** the area of a circle is $A = \pi r^2$. Write $r$ in terms of $A$. What does the domain say about $A$?
4. **Composition:** with $f(x) = x + 1$ and $g(x) = 3x$, compute $f(g(2))$ and $g(f(2))$. (Answers: 7 and 9.) Why are they different?
5. **Linear chain:** in the notebook, change `layer1` to `-2 * x + 4` and `layer2` to `0.5 * x + 1`. Predict the combined line by hand before running. (Answer: $-x + 3$.)
6. **ReLU corner:** for the same two layers with ReLU in between, where is the corner? Check by plotting.
7. **Domain hunt:** what is the domain of $\frac{1}{x - 3}$? Of $\sqrt{x - 3}$? Try values in NumPy and see `inf` or `nan` appear (use `np.errstate` to hide warnings).
8. **Think:** write your mobile plan, your school-bus fare or a cab fare as a function. Name the variable, the constants and the output.

---

## 15. Quick Revision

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

## 16. Further Reading

- M. P. Deisenroth, A. A. Faisal, C. S. Ong, *Mathematics for Machine Learning*, Cambridge University Press, 2020. Free at [mml-book.github.io](https://mml-book.github.io/).
- Khan Academy, *Algebra 1* (variables, expressions, functions): [khanacademy.org/math/algebra](https://www.khanacademy.org/math/algebra).
- Python documentation, *Operator precedence*: [docs.python.org/3/reference/expressions.html#operator-precedence](https://docs.python.org/3/reference/expressions.html#operator-precedence).
- Python documentation, *Floating-point arithmetic: issues and limitations*: [docs.python.org/3/tutorial/floatingpoint.html](https://docs.python.org/3/tutorial/floatingpoint.html).
- A. Zhang, Z. C. Lipton, M. Li, A. J. Smola, *Dive into Deep Learning*, section 5.1 "Multilayer Perceptrons" (why activation functions are needed). Free at [d2l.ai](https://d2l.ai/).

---

[Back to Algebra](../README.md) · [Course home](../../../README.md) · Next: [Lesson 02 - Linear equations](../02_Linear_Equations/README.md)
