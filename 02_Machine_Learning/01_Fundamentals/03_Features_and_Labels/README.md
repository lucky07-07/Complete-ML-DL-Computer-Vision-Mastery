# Features and Labels

> **Time:** about 12 minutes · **Notebook:** [open the notebook](03_features_and_labels.ipynb)

## Meaning

A **feature** is one measurable fact about an example, such as a house's size. The **label** (or **target**) is the answer we want to predict, such as its price. A dataset is a table: each **row** is one example and each **column** is a feature, with the label in its own column.

If the label is a number, the task is **regression**. If the label is a category (spam / not spam), the task is **classification**.

## Why we need it

- A model can only use what is in its features; good features matter more than clever models.
- Knowing the label type tells you which algorithms and metrics to use.
- Spotting a feature that secretly contains the answer prevents fake results.

## How it works

1. Write down the question you want answered: that is the label.
2. List facts that are known **before** the answer and could help: those are the features.
3. Turn each feature into a number (sizes stay numbers, colours become 0/1 columns).
4. Check each feature against the label, for example with a scatter plot or a correlation.

## Architecture

<!-- visual: ml-features-labels -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/01_Fundamentals/03_Features_and_Labels/) to play, pause, step and change the settings.

**Try this:** pick different features with *feature to plot*. Size and rooms line up with price (a strong correlation, r close to 1); the house number does not. A useful feature makes the label easier to guess.

## Input → output

| Input | Output |
|---|---|
| A table of features X (one row per example) | The label y for each row |

## Formula

$$
X = \begin{bmatrix} x_{11} & \cdots & x_{1d} \\ \vdots & & \vdots \\ x_{n1} & \cdots & x_{nd} \end{bmatrix}, \qquad y = \begin{bmatrix} y_1 \\ \vdots \\ y_n \end{bmatrix}
$$

- $n$: number of examples (rows)
- $d$: number of features (columns)
- $x_{ij}$: feature j of example i
- $y_i$: the label of example i

## When to use it

- Every supervised learning problem starts by naming its features and label.
- Unsupervised learning uses features only, with no label.

## Example

To predict diabetes progression one year ahead, features are age, sex, body-mass index, blood pressure and six blood tests; the label is a disease score. This is scikit-learn's built-in diabetes dataset.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| A simple table works with almost every algorithm | Real data needs cleaning and encoding first |
| Clear features make models easier to explain | A missing important feature limits every model |

## Common mistakes

- Using a feature that is only known after the answer (for example, "refund issued" to predict fraud). This is data leakage.
- Treating ID numbers or row numbers as useful features.
- Calling a 0/1 label a regression target and predicting 0.37 without meaning to.

## Python implementation

```python
from sklearn.datasets import load_diabetes
data = load_diabetes(as_frame=True)
X, y = data.data, data.target
print("rows (examples):", X.shape[0], " columns (features):", X.shape[1])
print("feature names:", list(X.columns))
print(X.head(3).round(3))
print("first three labels:", y.head(3).tolist())

# Which single feature lines up best with the label?
corr = X.corrwith(y).sort_values(key=abs, ascending=False)
print(corr.round(2))

# Regression or classification? Look at the label.
print("label type:", y.dtype, " distinct values:", y.nunique(), "-> regression")
```

Output:

```text
rows (examples): 442  columns (features): 10
feature names: ['age', 'sex', 'bmi', 'bp', 's1', 's2', 's3', 's4', 's5', 's6']
     age    sex    bmi     bp     s1     s2     s3     s4     s5     s6
0  0.038  0.051  0.062  0.022 -0.044 -0.035 -0.043 -0.003  0.020 -0.018
1 -0.002 -0.045 -0.051 -0.026 -0.008 -0.019  0.074 -0.039 -0.068 -0.092
2  0.085  0.051  0.044 -0.006 -0.046 -0.034 -0.032 -0.003  0.003 -0.026
first three labels: [151.0, 75.0, 141.0]
bmi    0.59
s5     0.57
bp     0.44
s4     0.43
s3    -0.39
s6     0.38
s1     0.21
age    0.19
s2     0.17
sex    0.04
dtype: float64
label type: float64  distinct values: 214 -> regression
```

## Quick questions

### Interview questions

**Q1. What is the difference between a feature and a label?**
Features are the inputs the model reads; the label is the answer it must predict. In a table, features are the input columns and the label is the target column.

**Q2. How do you tell regression from classification?**
Look at the label: a continuous number (price, temperature) is regression; a category from a fixed set (cat/dog, yes/no) is classification.

**Q3. Why is a feature known only after the outcome dangerous?**
It leaks the answer. The model looks great in testing but fails in real use, where that feature is not available yet.

### Check yourself

**1.** Predicting tomorrow's temperature in °C is...
(a) classification (b) regression (c) clustering (d) reinforcement learning

**2.** In a data table, one row is usually...
(a) one feature (b) one example (c) the label (d) the model

**3.** Which is the worst feature for predicting house price?
(a) floor area (b) number of rooms (c) the house's ID number (d) distance to the city centre

<details>
<summary><b>Answers</b></summary>

1. **(b) regression.** The label is a continuous number.
2. **(b) one example.** Each row is one example; columns are features.
3. **(c) the house's ID number.** An ID number has no real link to the price.

</details>

---

Previous: [How Machines Learn: the Training Loop](../02_How_Machines_Learn/README.md) · Next: [Training, Validation and Test Sets](../04_Train_Validation_Test/README.md)
