# Lesson 00 - What is mathematics, and why does a computer need it to learn?

> - **Helpful background (optional):** school arithmetic (adding, multiplying, squaring a number). Nothing else.
> - **Notebook:** [open the notebook](00_why_mathematics.ipynb)
> - **Next:** [Algebra, lesson 01 - Variables, expressions and functions](../01_Algebra/01_Variables_and_Functions/README.md)
> - **Time:** about 60 minutes of reading plus 20 minutes in the notebook
> - **Hardware:** any laptop; the notebook runs in a few seconds

---

## The idea

**Mathematics** is the language we use to describe *patterns* and *quantities* exactly. It answers questions like "how much?", "how fast is it changing?", "how likely is it?" and "what is the best choice?"

**Machine learning** means a computer finds a rule from examples instead of being told the rule.

A computer can only store and calculate with **numbers**. So to learn anything, it needs:

1. a way to turn the world (pictures, words, houses) into numbers,
2. a way to write a rule that turns input numbers into an answer,
3. a way to measure how wrong that rule is, and
4. a way to change the rule so it becomes less wrong.

Each of these four needs is a part of mathematics. That is the whole reason this course starts with maths.

> **New words**
> - **Rule / model / function:** a recipe that takes numbers in and gives a number out. "Model" is the ML word for it.
> - **Example / data point:** one past case where we know both the input and the right answer.
> - **Error:** the gap between what the rule predicted and the right answer.

---

## Why it matters



---

## Example

You join a new food-delivery app. You do not know how they price delivery, but you see your last four bills:

| Distance | Fee |
|---:|---:|
| 1 km | ₹30 |
| 2 km | ₹50 |
| 3 km | ₹70 |
| 4 km | ₹90 |

Your brain quickly notices: every extra km adds ₹20, and there seems to be ₹10 on top. So you guess **fee = 20 × distance + 10**, and you can now predict a 6 km order: 20 × 6 + 10 = ₹130.

What you just did *is* machine learning, done in your head:

- you turned the situation into **numbers** (km and ₹),
- you guessed the **shape** of the rule (a straight line),
- you checked the guess against the examples (is the **error** zero?),
- you used the rule to **predict** something new.

A computer does exactly this, but with millions of examples and millions of numbers in the rule, which is far too many to do in your head. Maths is what lets it do the same thing at that scale.

---

## Picture it

### Traditional programming vs machine learning

```mermaid
flowchart LR
    subgraph T["Traditional programming"]
        direction LR
        R1["Rules<br/>(written by a person)"] --> P1["Computer"]
        D1["Data"] --> P1
        P1 --> A1["Answers"]
    end
    subgraph M["Machine learning"]
        direction LR
        D2["Data"] --> P2["Computer<br/>+ maths"]
        A2["Answers<br/>(labels)"] --> P2
        P2 --> R2["Rules<br/>(the learned model)"]
    end
```

**What to notice:** in traditional programming a person writes the rules. In machine learning the person supplies examples with answers, and the computer produces the rules. Maths is what sits inside the "Computer + maths" box.

### The learning loop

```mermaid
flowchart LR
    G["Guess the<br/>parameters"] --> P["Predict on<br/>every example"]
    P --> E["Measure the error<br/>(loss)"]
    E --> C{"Error small<br/>enough?"}
    C -- "No" --> I["Change parameters<br/>to reduce error"]
    I --> P
    C -- "Yes" --> U["Use the model<br/>on new data"]
```

**What to notice:** learning is a loop, not a single calculation. Every trip round the loop should make the error a little smaller.

### Which branch of maths does which job

```mermaid
flowchart TD
    W["The real world:<br/>photos, text, houses"] -->|"Linear algebra<br/>turns them into vectors and matrices"| N["Numbers"]
    N -->|"Algebra<br/>gives the rule a shape: y = w x + b"| R["A rule (model)"]
    R -->|"Statistics<br/>averages the mistakes into one number"| L["Error (loss)"]
    L -->|"Calculus<br/>finds which way is downhill"| S["Slope (gradient)"]
    S -->|"Optimization<br/>takes a step downhill"| R
    P["Probability"] -.->|"describes noise and<br/>how sure the model is"| R
```

### To a computer, a picture is a grid of numbers

![An 8x8 smiley face shown as a picture and as the grid of numbers the computer stores](images/fig01_image_as_numbers.png)

**What to notice:** the two panels are the *same data*. The computer never sees a face, only 64 numbers between 0 (black) and 255 (white). The two `120`s are grey.

### Three guesses at the delivery rule

![Three straight-line guesses through four points, with the errors drawn as red dashed lines](images/fig02_guesses_and_errors.png)

**What to notice:** each red dashed line is one mistake. As the guess improves (left to right), the red lines shrink, and so does the MSE (the average of the squared red lengths).

### The error has a shape: a bowl

![MSE plotted against w forms a U-shaped bowl with its lowest point at w = 20](images/fig03_error_bowl.png)

**What to notice:** if we keep `b = 10` and try every `w`, the error traces a bowl. The best rule is at the bottom (w = 20). Training a model is *finding the bottom of a bowl*, except real models have bowls in millions of dimensions.

### Real data is noisy

![Thirty noisy simulated delivery orders with the true rule and the learned line almost on top of each other](images/fig04_noisy_fit.png)

**What to notice:** no line goes through every dot, so the error can never reach zero. Still, the learned line (blue) lands very close to the true rule (green dashed) that we used to create the data.

### Probability: randomness settles down

![The running fraction of heads over 5000 coin flips settles near 0.5](images/fig05_coin_flips.png)

**What to notice:** a single coin flip is unpredictable, but the *fraction* of heads settles near 0.5 as flips pile up. That settled value is what a probability means.

### 5i. Sneak peek: walking downhill

![Gradient descent steps moving down the error bowl towards w = 20](images/fig06_gradient_descent_preview.png)

**What to notice:** instead of trying every `w`, gradient descent starts at `w = 0` and keeps stepping downhill. Steps are large where the bowl is steep and small near the bottom.

---

## The maths

### The rule: a straight line

$$\hat{y} = w\,x + b$$

| Symbol | Read as | Meaning in the delivery example |
|---|---|---|
| $x$ | "x" | the input: distance in km |
| $\hat{y}$ | "y-hat" | the **predicted** fee. The hat means "our guess" |
| $y$ | "y" | the **real** fee from the bill |
| $w$ | "weight" | how much the fee goes up per km (the **slope** of the line) |
| $b$ | "bias" | the fee at 0 km (where the line crosses the vertical axis) |

$w$ and $b$ are the **parameters**. Learning means finding good values for them.

### The error for one example

$$\text{error}_i = \hat{y}_i - y_i$$

The small $i$ means "example number $i$". So $\hat{y}_3$ is the prediction for the 3rd order and $y_3$ is its real fee.

### The total error: Mean Squared Error (MSE)

$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n} \left(\hat{y}_i - y_i\right)^2$$

| Piece | Meaning |
|---|---|
| $n$ | number of examples (here 4) |
| $\sum_{i=1}^{n}$ | "sigma": add up the thing after it for $i = 1, 2, \dots, n$ |
| $(\hat{y}_i - y_i)^2$ | the error for example $i$, squared |
| $\frac{1}{n}$ | divide by $n$, so this is an average |

**Why square?** Two reasons. (1) Errors of −10 and +10 would cancel to 0 if we just added them, hiding two mistakes. Squaring makes every error positive. (2) Squaring punishes big mistakes much more than small ones: an error of 10 costs 100, but an error of 40 costs 1600.

### Solved example: three guesses by hand

Data: $x = [1, 2, 3, 4]$, $y = [30, 50, 70, 90]$.

**Guess 1: $w = 10,\ b = 10$**

| $x$ | $\hat{y} = 10x + 10$ | $y$ | error $\hat{y}-y$ | error² |
|---:|---:|---:|---:|---:|
| 1 | 20 | 30 | −10 | 100 |
| 2 | 30 | 50 | −20 | 400 |
| 3 | 40 | 70 | −30 | 900 |
| 4 | 50 | 90 | −40 | 1600 |

$\text{MSE} = (100 + 400 + 900 + 1600)/4 = 3000/4 = \mathbf{750}$

**Guess 2: $w = 20,\ b = 0$.** Predictions are 20, 40, 60, 80. Every error is −10, every squared error is 100, so $\text{MSE} = 400/4 = \mathbf{100}$.

**Guess 3: $w = 20,\ b = 10$.** Predictions are 30, 50, 70, 90, exactly right. $\text{MSE} = \mathbf{0}$.

The notebook prints the same three numbers: 750.0, 100.0, 0.0.

### Deriving the bowl

Keep $b = 10$ and let $w$ vary. The real fees follow $y = 20x + 10$, so each error is

$$\hat{y}_i - y_i = (w x_i + 10) - (20 x_i + 10) = (w - 20)\,x_i$$

Square it and average:

$$\text{MSE}(w) = \frac{1}{4}\sum_{i=1}^{4} (w-20)^2 x_i^2 = (w-20)^2 \cdot \frac{1^2 + 2^2 + 3^2 + 4^2}{4} = (w-20)^2 \cdot \frac{30}{4} = 7.5\,(w-20)^2$$

This is a **parabola** (a U-shape) with its lowest point at $w = 20$, which is the bowl in figure 5f. Check: at $w = 10$, $7.5 \times (-10)^2 = 750$, matching Guess 1. The notebook checks $w = 0, 10, 20, 30$ against the computer and they match exactly (3000, 750, 0, 750).

### Preview: the slope tells us which way is downhill

The **derivative** of $\text{MSE}(w)$ is its slope at each point. You will learn how to compute it in the Calculus lesson; for now, take it on trust:

$$\frac{d\,\text{MSE}}{dw} = 15\,(w - 20)$$

- At $w = 0$: slope $= -300$. Negative slope means the curve goes *down* as $w$ grows, so increase $w$.
- At $w = 30$: slope $= +150$. Positive slope, so decrease $w$.
- At $w = 20$: slope $= 0$. Flat: we are at the bottom.

**Gradient descent** turns this into a rule:

$$w_{\text{new}} = w_{\text{old}} - \eta \cdot \text{slope}$$

where $\eta$ ("eta") is the **learning rate**, the size of each step. With $\eta = 0.02$ and starting at $w = 0$:

- Step 1: $w = 0 - 0.02 \times (-300) = 6$
- Step 2: slope at 6 is $15 \times (6 - 20) = -210$, so $w = 6 - 0.02 \times (-210) = 10.2$
- Step 3: slope at 10.2 is $-147$, so $w = 10.2 + 2.94 = 13.14$

The notebook continues: 15.2, 16.64, 17.65, ... and reaches 19.91 after 15 steps, without ever trying every value.

---

## In Python

The core of the lesson in a few lines. The full notebook adds the pictures, the noisy data and the coin flips.

```python
import numpy as np

# 1. Represent: examples as numbers
distance = np.array([1, 2, 3, 4])        # input x
fee      = np.array([30, 50, 70, 90])    # correct answer y

# 2. The rule shape
def predict(x, w, b):
    return w * x + b

# 3. How wrong is a rule?
def mse(y_pred, y_true):
    return np.mean((y_pred - y_true) ** 2)

# 4. Try three guesses
for w, b in [(10, 10), (20, 0), (20, 10)]:
    print(w, b, mse(predict(distance, w, b), fee))

# 5. Improve automatically: gradient descent on w (b kept at 10)
def slope(w):
    return np.mean(2 * (predict(distance, w, 10) - fee) * distance)

w = 0.0
for step in range(15):
    w = w - 0.02 * slope(w)
print("learned w:", round(w, 2))
```

Output:

```
10 10 750.0
20 0 100.0
20 10 0.0
learned w: 19.91
```

---

## Interview questions

### Beginner

**Q1. Why do computers need numbers to learn?**
A computer's hardware can only store and calculate with numbers. Pictures, text and sound must be converted into numbers (pixels, character codes, audio samples) before any learning can happen.

**Q2. What is the difference between traditional programming and machine learning?**
In traditional programming a person writes the rules and the computer applies them to data. In machine learning the person provides data together with correct answers, and the computer finds the rules.

### Intermediate

**Q3. Why does MSE square the errors instead of just adding them?**
Adding raw errors lets positive and negative errors cancel, so a bad model could score 0. Squaring makes all errors positive and also penalises large errors much more than small ones. Squaring also gives a smooth curve whose slope is easy to compute, which gradient descent needs.

**Q4. Why can't we just try every possible parameter value?**
With one parameter we can (we did, in figure 5f). But a model with $k$ parameters, each tried at 100 values, needs $100^k$ tries. Modern networks have millions of parameters, so that is impossible. Calculus gives the downhill direction directly, so we only need to evaluate the model at the points we actually step through.

### Advanced

**Q5. Why does gradient descent take smaller steps near the minimum, even with a fixed learning rate?**
The step is learning rate × slope. Near the bottom of the bowl the slope is close to zero, so the step is small. In our example the slope is $15(w-20)$, which shrinks linearly as $w$ approaches 20.

**Q6. What happens if the learning rate is too large?**
Each step overshoots the bottom. Here the update is $w_{\text{new}} - 20 = (1 - 15\eta)(w_{\text{old}} - 20)$. If $|1 - 15\eta| > 1$, which means $\eta > 2/15 \approx 0.133$, the distance from 20 grows each step and training diverges. Between $1/15$ and $2/15$ it zig-zags across the bottom but still converges.

### Scenario-based

**S1. A friend's model predicts house prices with MSE 0 on their training data. Should they celebrate?**
Not yet. Zero training error often means the model has memorised the examples, noise included (overfitting). They must check the error on houses the model has never seen. Real prices contain noise, so a perfect fit is suspicious.

**S2. Your model's error goes *up* every training step. What would you check first?**
The learning rate. If it is too large the steps overshoot and diverge (Q6). Then check the sign of the update (it should be minus the slope) and that the inputs are on a sensible scale.


---

## Test yourself

Try all six before opening the answers.

**1.** A grayscale image of size 28 × 28 is stored as how many numbers?
(a) 28 (b) 56 (c) 784 (d) 2352

**2.** In $\hat{y} = wx + b$, what does $b$ represent?
(a) the slope (b) the prediction at $x = 0$ (c) the error (d) the number of examples

**3.** For $x = [1, 2]$, $y = [3, 5]$ and the guess $\hat{y} = 2x$, what is the MSE?
(a) 0 (b) 1 (c) 2 (d) 4

**4.** Which branch of maths tells us which direction to change a parameter to reduce error?
(a) Probability (b) Calculus (c) Geometry (d) Combinatorics

**5.** Why are errors squared in MSE?
(a) To make the numbers smaller (b) So positive and negative errors do not cancel (c) Because computers cannot store negative numbers (d) To make training faster on GPUs

**6.** In machine learning, what does the computer receive as input to the learning process?
(a) Rules only (b) Data only (c) Data and correct answers (d) Answers only

<details>
<summary><b>Answers and explanations</b></summary>

1. **(c) 784.** 28 × 28 = 784 pixels, one number each. (2352 = 784 × 3 would be a colour image.)
2. **(b)** At $x = 0$, $\hat{y} = w \cdot 0 + b = b$. It is where the line crosses the vertical axis.
3. **(b) 1.** Predictions are 2 and 4. Errors are −1 and −1. Squares are 1 and 1. Mean = 1.
4. **(b) Calculus.** Derivatives give the slope of the loss, which points uphill; we step the other way.
5. **(b)** Without squaring, +10 and −10 would add to 0 and hide two mistakes. Squaring also punishes large errors more.
6. **(c)** The computer gets examples *with* their answers and produces the rule.

</details>

---

## Practice

1. **By hand:** for $x = [1, 2, 3]$, $y = [4, 7, 10]$, compute the MSE of the guesses $\hat{y} = 3x$ and $\hat{y} = 3x + 1$. Which is better? (Answer: 1.0 and 0.0.)
2. **Draw your own image:** in the notebook, change the `smiley` array into a 8 × 8 letter "A" or a heart. Rerun the cell.
3. **Your name as numbers:** use `ord()` on your name. Then use `chr()` to turn the numbers back into letters.
4. **A bigger bowl:** in section 3 of the notebook, change the fixed `b` from 10 to 0. Where is the bottom of the bowl now, and is the lowest MSE still 0? Explain why.
5. **Learning-rate experiment:** in section 6 of the notebook, try learning rates 0.01, 0.05, 0.1, 0.14. Which converge, which zig-zag, which explode? Compare with the limit $2/15 \approx 0.133$ from Q6.

---

## Quick revision

- A computer only understands **numbers**. Pictures → pixel grids, text → codes, objects → feature vectors.
- **Machine learning** = the computer finds the rule from **examples with answers**.
- A **model** is a rule with unknown numbers called **parameters** (e.g. $\hat{y} = wx + b$).
- **Loss** = one number for how wrong the model is. **MSE** $= \frac{1}{n}\sum(\hat{y}_i - y_i)^2$.
- Squaring stops errors cancelling and punishes big mistakes.
- **Training** = repeat: predict → measure loss → adjust parameters. **Inference** = use the trained model.
- The loss as a function of the parameters has a shape; for linear regression it is a **bowl**. Best parameters = bottom of the bowl.
- **Gradient descent:** $w \leftarrow w - \eta \cdot \text{slope}$. Big steps where steep, small near the bottom; too large $\eta$ diverges.
- Real data is **noisy**, so the lowest loss is above zero and learned parameters are close to, not equal to, the truth.
- Maths map: **linear algebra** (represent), **algebra** (rule shape), **statistics** (measure), **probability** (uncertainty), **calculus** (direction), **optimization** (improve).

---

## Further reading

- M. P. Deisenroth, A. A. Faisal, C. S. Ong, *Mathematics for Machine Learning*, Cambridge University Press, 2020. Chapter 1 gives the same "why maths" overview. Free at [mml-book.github.io](https://mml-book.github.io/).
- A. Zhang, Z. C. Lipton, M. Li, A. J. Smola, *Dive into Deep Learning*, chapter 1 "Introduction". Free at [d2l.ai](https://d2l.ai/).
- NumPy absolute beginner's guide: [numpy.org/doc/stable/user/absolute_beginners.html](https://numpy.org/doc/stable/user/absolute_beginners.html)

---

[Back to Mathematics](../README.md) · [Course home](../../README.md) · Next: [Algebra, lesson 01](../01_Algebra/01_Variables_and_Functions/README.md)
