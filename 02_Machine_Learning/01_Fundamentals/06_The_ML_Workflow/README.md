# The Machine Learning Workflow

> **Time:** about 14 minutes · **Notebook:** [open the notebook](06_the_ml_workflow.ipynb)

## Meaning

Real ML projects follow the same loop of stages: **define the problem**, **collect data**, **clean and explore** it, **engineer features**, **train** models, **evaluate** them, **deploy** the best one, and **monitor** it. When monitoring shows the world has changed, you go back and repeat.

## Why we need it

- Most project failures come from the early stages (wrong question, bad data), not the algorithm.
- A fixed checklist stops you from skipping evaluation or leaking test data.
- Models go stale; the loop makes retraining a normal step, not an emergency.

## How it works

1. **Define:** what decision will the model support, and how will success be measured?
2. **Collect, clean and explore** the data: fix missing values, look at distributions.
3. **Features:** turn raw columns into useful numbers.
4. **Train and evaluate:** compare models on validation data, then test once.
5. **Deploy and monitor:** serve predictions, watch accuracy and input drift, retrain when needed.

## Architecture

<!-- visual: ml-workflow -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/01_Fundamentals/06_The_ML_Workflow/) to play, pause, step and change the settings.

**Try this:** follow the moving token through the eight stages. The orange path at the end shows the most important idea: monitoring sends you back to the start.

## Input → output

| Input | Output |
|---|---|
| A business question and raw data | A deployed, monitored model (and a reason to retrain) |

## Formula

$$
\text{pipeline}(x) = \text{model}\big(\text{features}(\text{clean}(x))\big)
$$

- $\text{clean}$: the same cleaning used in training
- $\text{features}$: the same feature steps used in training
- $\text{model}$: the trained model

## When to use it

- Every project, small or large.
- Use a scikit-learn **Pipeline** so cleaning and features are applied identically at training and at prediction time.

## Example

A hospital wants to flag biopsy results that need a second look. The team defines recall (catch every cancer) as the main metric, cleans 569 records, scales the 30 measurements, trains logistic regression in a pipeline, checks it with cross-validation, tests once, and reviews it every month.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Repeatable and easy to review | Takes discipline and time |
| Pipelines prevent training/serving mismatch | Monitoring needs infrastructure |

## Common mistakes

- Starting with the algorithm before defining the metric.
- Fitting the scaler on all data before splitting.
- Deploying and never checking the model again.

## Python implementation

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, accuracy_score

# 1-2. Problem: flag malignant tumours. Data: 569 biopsies, 30 measurements.
X, y = load_breast_cancer(return_X_y=True)
y = 1 - y            # make 1 = malignant
print("examples:", X.shape[0], " features:", X.shape[1], " malignant share:", round(y.mean(), 2))

# 3. Split before anything else
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

# 4-5. Features + model in one pipeline, checked with 5-fold cross-validation
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
cv = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="recall")
print("cross-validated recall:", cv.round(3), " mean", round(cv.mean(), 3))

# 6. Test once
pipe.fit(X_tr, y_tr)
pred = pipe.predict(X_te)
print("test accuracy:", round(accuracy_score(y_te, pred), 3), " test recall:", round(recall_score(y_te, pred), 3))

# 7. "Deploy": the pipeline scales and predicts in one call
print("prediction for one new record:", pipe.predict(X_te[:1])[0], " true:", y_te[0])
```

Output:

```text
examples: 569  features: 30  malignant share: 0.37
cross-validated recall: [0.971 0.971 1.    0.941 1.   ]  mean 0.976
test accuracy: 0.974  test recall: 0.952
prediction for one new record: 0  true: 0
```

## Quick questions

### Interview questions

**Q1. Why is defining the metric the first step?**
The metric decides which model is "best". A cancer screen needs high recall, a spam filter needs high precision; the same model can win on one and lose on the other.

**Q2. What is a scikit-learn Pipeline for?**
It chains preprocessing and the model so they are fitted only on training data and applied identically at prediction time, which prevents leakage and mismatch.

**Q3. What does monitoring look for after deployment?**
Drops in accuracy (when labels arrive), and drift: new inputs that look different from the training data.

### Check yourself

**1.** Which step should come first?
(a) training (b) defining the problem and metric (c) deployment (d) hyperparameter tuning

**2.** Fitting the scaler on all rows before splitting causes...
(a) faster training (b) data leakage (c) underfitting (d) nothing

**3.** Why monitor a deployed model?
(a) the code may change by itself (b) the real-world data can drift away from the training data (c) to make it train faster (d) it is not needed

<details>
<summary><b>Answers</b></summary>

1. **(b) defining the problem and metric.** Everything else depends on what you are trying to achieve.
2. **(b) data leakage.** Test-set statistics leak into training.
3. **(b) the real-world data can drift away from the training data.** When inputs drift, accuracy usually drops.

</details>

---

Previous: [Underfitting, Overfitting and the Bias-Variance Trade-off](../05_Overfitting_and_Bias_Variance/README.md)
