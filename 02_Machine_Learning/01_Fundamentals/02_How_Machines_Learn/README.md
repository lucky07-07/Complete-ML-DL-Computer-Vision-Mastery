# How Machines Learn: the Training Loop

> **Time:** about 15 minutes · **Notebook:** [open the notebook](02_how_machines_learn.ipynb)

## Meaning

A model **learns** by repeating a loop: make a guess, measure how wrong it was (the **loss**), and nudge its numbers (the **parameters**) to be a little less wrong. After enough rounds the guesses become good. Using the finished model on new inputs is called **inference**.

*Analogy:* tuning a guitar string. Pluck, listen how far off it is, turn the peg a little, and pluck again.

## Why we need it

- It turns "find the best rule" into many small, easy steps.
- The same loop trains a straight line and a billion-parameter network.
- It separates what the model learns (parameters) from what you choose (hyperparameters).

## How it works

1. **Predict:** run the inputs through the model with its current parameters.
2. **Measure:** compare predictions to the true answers with a loss, such as the average squared error.
3. **Adjust:** move each parameter a small step in the direction that lowers the loss. The step size is the **learning rate**.
4. **Repeat** until the loss stops falling.
5. **Inference:** freeze the parameters and predict for new inputs.

## Architecture

<!-- visual: ml-learning-loop -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/01_Fundamentals/02_How_Machines_Learn/) to play, pause, step and change the settings.

**Try this:** watch the three boxes light up in turn and the loss curve fall. Raise the *learning rate* and the line jumps around; lower it and learning crawls. At the end, change *new student: hours studied* to see inference: the frozen model just computes an answer, with no more learning.

## Input → output

| Input | Output |
|---|---|
| Training examples, a starting guess for the parameters | Learned parameters, then predictions for new inputs |

## Formula

$$
w \leftarrow w - \eta \, \frac{\partial L}{\partial w}, \qquad L = \frac{1}{n}\sum_{i=1}^n (\hat{y}_i - y_i)^2
$$

- $w$: a parameter the model learns
- $\eta$: the learning rate (a hyperparameter you choose)
- $L$: the loss: how wrong the model is on average
- $\partial L / \partial w$: which way, and how strongly, the loss changes when w changes

## When to use it

- Any model with numbers to learn: linear models, neural networks, boosting.
- When there is no direct formula for the best parameters, or the data is too big for one.

## Example

A model predicts exam marks from study hours. It starts with a flat guess of 50 marks for everyone. After each loop it raises the slope a little, until the line passes through the cloud of students. Then it predicts about 73 marks for a new student who studied 6 hours.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Simple and general | Learning rate must be chosen well |
| Works on huge datasets in small batches | Can stop at a poor solution on bumpy losses |
| Loss curve shows progress clearly | Needs many rounds for big models |

## Common mistakes

- Confusing parameters (learned, like the slope) with hyperparameters (chosen by you, like the learning rate).
- Setting the learning rate too high, so the loss explodes instead of falling.
- Continuing to train while the loss on held-out data goes up.

## Python implementation

```python
import numpy as np
rng = np.random.default_rng(0)
hours = rng.uniform(0, 10, 40)
marks = 35 + 6 * hours + rng.normal(0, 5, 40)

w, b, lr = 0.0, 50.0, 0.01          # parameters w, b; hyperparameter lr
for step in range(2001):
    pred = w * hours + b             # 1. predict
    err = pred - marks
    loss = (err ** 2).mean()         # 2. measure
    w -= lr * 2 * (err * hours).mean()   # 3. adjust
    b -= lr * 2 * err.mean()
    if step in (0, 10, 100, 500, 2000):
        print(f"step {step:4d}  loss {loss:8.2f}  w {w:5.2f}  b {b:6.2f}")

# Inference: the parameters are frozen, we only compute
print("predicted marks for 6 hours:", round(w * 6 + b, 1))

# The learning rate matters: too big and the loss blows up
w2, b2 = 0.0, 50.0
for step in range(6):
    err = w2 * hours + b2 - marks
    w2 -= 0.05 * 2 * (err * hours).mean(); b2 -= 0.05 * 2 * err.mean()
    print("lr 0.05, step", step, "loss", round(((w2 * hours + b2 - marks) ** 2).mean()))
```

Output:

```text
step    0  loss   730.38  w  3.14  b  50.37
step   10  loss    79.93  w  4.16  b  49.81
step  100  loss    50.75  w  4.87  b  44.79
step  500  loss    29.32  w  6.03  b  36.71
step 2000  loss    28.81  w  6.23  b  35.25
predicted marks for 6 hours: 72.7
lr 0.05, step 0 loss 5369
lr 0.05, step 1 loss 43375
lr 0.05, step 2 loss 354671
lr 0.05, step 3 loss 2904273
lr 0.05, step 4 loss 23786097
lr 0.05, step 5 loss 194812895
```

## Quick questions

### Interview questions

**Q1. What is the difference between a parameter and a hyperparameter?**
A parameter is learned from data during training (like a weight). A hyperparameter is set by you before training (like the learning rate or the number of trees).

**Q2. What happens if the learning rate is too large or too small?**
Too large: the steps overshoot and the loss can grow without limit. Too small: training is very slow and may stop before reaching a good solution.

**Q3. What is the difference between training and inference?**
Training changes the parameters to lower the loss. Inference keeps the parameters fixed and only computes predictions for new inputs.

### Check yourself

**1.** Which of these is a hyperparameter?
(a) The slope learned by the model (b) The learning rate (c) The bias learned by the model (d) The model's prediction

**2.** What does the loss measure?
(a) How fast training runs (b) How wrong the predictions are (c) How many features there are (d) The size of the dataset

**3.** During inference the model...
(a) updates its weights (b) computes the loss (c) only makes predictions (d) collects new labels

<details>
<summary><b>Answers</b></summary>

1. **(b) The learning rate.** You choose the learning rate; the model learns the slope and bias.
2. **(b) How wrong the predictions are.** A lower loss means predictions closer to the true answers.
3. **(c) only makes predictions.** Inference uses the frozen model.

</details>

---

Previous: [What is Machine Learning?](../01_What_is_Machine_Learning/README.md) · Next: [Features and Labels](../03_Features_and_Labels/README.md)
