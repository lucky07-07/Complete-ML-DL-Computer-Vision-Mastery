# What is Machine Learning?

> **Time:** about 12 minutes · **Notebook:** [open the notebook](01_what_is_machine_learning.ipynb)

## Meaning

**Machine learning (ML)** means a computer finds a rule from **examples** instead of a person writing the rule by hand. You show it many inputs together with the right answers, and it works out the pattern that links them. Later it uses that pattern on inputs it has never seen.

*Analogy:* nobody gave you a written rule for telling cats from dogs. You saw lots of both, and your brain found the pattern. ML does the same with numbers.

## Why we need it

- Some rules are too hard to write down (what makes a face a face?).
- Rules change: spam tricks change every month, and a learned rule can be retrained on new examples.
- Data is cheap and plentiful, so letting the computer find the rule saves human effort.

## How it works

1. Collect **examples**: inputs together with the correct answers.
2. Pick a **model**: a family of possible rules, such as "spam if links > some number".
3. **Train**: try settings of the rule and keep the one that makes the fewest mistakes on the examples.
4. **Use** the learned rule on new inputs and check how often it is right.

## Architecture

<!-- visual: ml-what-is-ml -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/01_Fundamentals/01_What_is_Machine_Learning/) to play, pause, step and change the settings.

**Try this:** the dashed black line is a rule a person guessed (spam if more than 7 links). Press play: the blue line is the rule the computer learns from the examples. Move the *examples to learn from* slider down to 4 and up to 60 and watch the accuracy on 400 new emails. Few examples can mislead the learner; more examples usually help.

## Input → output

| Input | Output |
|---|---|
| Examples with answers (emails + spam/not spam) | A rule (model) that labels new emails |

## Formula

$$
\hat{y} = f_\theta(x), \qquad \theta^* = \arg\min_\theta \sum_{i=1}^{n} \text{mistake}\big(f_\theta(x_i),\, y_i\big)
$$

- $x$: the input (for example, the number of links)
- $y$: the correct answer
- $\hat{y}$: the model's guess
- $\theta$: the settings the model learns (here, the cut-off)

## When to use it

- There is a pattern, but it is hard to write as rules.
- You have (or can collect) enough examples with correct answers.
- Small mistakes are acceptable, or a person checks the important cases.

## Example

An email service sees millions of emails that users marked as spam. A model learns which words, links and senders go with spam, and filters new emails before anyone sees them.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Finds patterns too complex to write by hand | Needs many good examples |
| Improves when you add more data | Can learn wrong patterns from biased data |
| Can be retrained when the world changes | Its rule can be hard to explain |

## Common mistakes

- Using ML when a simple fixed rule already works perfectly (for example, checking if a number is even).
- Judging the model on the same examples it learned from.
- Thinking AI, ML and deep learning are the same thing. Deep learning is a part of ML, and ML is a part of AI.

## Python implementation

```python
import numpy as np
rng = np.random.default_rng(3)

# 200 emails: number of links, and whether it is spam (1) or not (0)
spam = rng.integers(0, 2, 200)
links = np.clip(np.where(spam == 1, 6, 2.3) + rng.normal(0, 1.5, 200), 0, 10)

# Traditional programming: a person writes the rule
hand_rule = lambda x: (x > 7).astype(int)
print("hand-written rule accuracy:", (hand_rule(links) == spam).mean())

# Machine learning: try every cut-off and keep the best one on the examples
cutoffs = np.arange(0, 10, 0.1)
errors = [((links > t).astype(int) != spam).sum() for t in cutoffs]
best = cutoffs[int(np.argmin(errors))]
print("learned cut-off: links >", round(best, 1))
print("learned rule accuracy:", ((links > best).astype(int) == spam).mean())

# The same idea with scikit-learn: a one-question decision tree
from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier(max_depth=1).fit(links.reshape(-1, 1), spam)
print("sklearn cut-off:", round(model.tree_.threshold[0], 2))
print("prediction for emails with 1 and 9 links:", model.predict([[1], [9]]))
```

Output:

```text
hand-written rule accuracy: 0.645
learned cut-off: links > 4.0
learned rule accuracy: 0.895
sklearn cut-off: 3.99
prediction for emails with 1 and 9 links: [0 1]
```

## Quick questions

### Interview questions

**Q1. What is the difference between traditional programming and machine learning?**
In traditional programming a person writes the rule and the computer applies it to data. In machine learning the computer receives data and answers, and produces the rule itself.

**Q2. How are AI, ML and deep learning related?**
AI is the broad goal of machines doing smart tasks. ML is one way to get there, by learning from data. Deep learning is a kind of ML that uses large neural networks.

**Q3. When would you not use machine learning?**
When an exact rule is known and simple, when there is too little data, or when every single mistake is unacceptable and the decision must be fully explainable.

### Check yourself

**1.** In machine learning, what does the computer produce?
(a) The data (b) The answers for the training data (c) The rule (model) (d) The hardware

**2.** Which is a subset of the other?
(a) AI is part of deep learning (b) Deep learning is part of machine learning (c) ML is part of deep learning (d) They are unrelated

**3.** Why judge a model on new emails, not the training emails?
(a) New emails are shorter (b) It already saw the training emails, so they flatter it (c) Training emails have no labels (d) It is faster

<details>
<summary><b>Answers</b></summary>

1. **(c) The rule (model).** It is given data and answers, and it outputs the rule.
2. **(b) Deep learning is part of machine learning.** Deep learning is one family of ML methods, and ML is part of AI.
3. **(b) It already saw the training emails, so they flatter it.** We care about how it does on data it has not seen.

</details>

---

Next: [How Machines Learn: the Training Loop](../02_How_Machines_Learn/README.md)
