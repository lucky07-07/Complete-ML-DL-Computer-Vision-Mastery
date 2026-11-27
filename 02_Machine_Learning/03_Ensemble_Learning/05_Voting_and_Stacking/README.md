# Voting and Stacking

> **Time:** about 14 minutes · **Notebook:** [open the notebook](05_voting_and_stacking.ipynb)

## Meaning

**Voting** combines several *different* models by majority vote (**hard voting**) or by averaging their probabilities (**soft voting**). **Stacking** goes one step further: a second-level model, the **meta-model**, learns *how much to trust* each base model, using their predictions as its inputs. To keep this honest, the meta-model is trained on **out-of-fold** predictions: predictions each base model made for rows it did not train on.

## Why we need it

- Different model types make different mistakes; combining them cancels some out.
- Stacking learns the best combination instead of giving every model the same vote.
- A common final step in competitions and production systems.

## How it works

1. Choose diverse base models (for example a linear model, k-NN and a tree ensemble).
2. Voting: predict with each and take the majority, or average probabilities.
3. Stacking: split the training data into k folds; each base model predicts each fold after training on the others.
4. Train the meta-model (often logistic regression) on these out-of-fold predictions.
5. At prediction time: base models predict, then the meta-model combines.

## Architecture

<!-- visual: ml-stacking -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/03_Ensemble_Learning/05_Voting_and_Stacking/) to play, pause, step and change the settings.

**Try this:** hover any map to compare the three base models' probabilities at the same point. In the *Compare* phase, look at the bars: here voting lands between the base models, while stacking learned to lean on the strongest model and matches or beats it.

## Input → output

| Input | Output |
|---|---|
| Predictions from several trained models | One combined prediction |

## Formula

$$
\text{soft voting: } \hat p(x) = \frac{1}{M}\sum_{m=1}^M p_m(x), \qquad \text{stacking: } \hat p(x) = g\big(p_1(x), \dots, p_M(x)\big)
$$

- $p_m(x)$: probability from base model m
- $M$: number of base models
- $g$: the meta-model, trained on out-of-fold predictions

## When to use it

- You already have several good, different models and want the last bit of accuracy.
- Not when latency, simplicity or explainability matter more than a small gain.

## Example

On the breast cancer data, a stack of logistic regression, k-NN and a random forest with a logistic-regression meta-model scores at least as well as the best single model on the test set.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Often beats each single model | More models to train and serve |
| Uses the strengths of different model types | Harder to explain |
| Stacking learns the weights | Gains are small when base models are similar |

## Common mistakes

- Training the meta-model on in-sample predictions, which leaks and overfits.
- Stacking five copies of nearly the same model: no diversity, no gain.
- Mixing uncalibrated probabilities in soft voting.

## Python implementation

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=1)

base = [("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
        ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(7))),
        ("rf", RandomForestClassifier(300, random_state=0))]
for name, m in base:
    print(f"{name:8} test accuracy {m.fit(X_tr, y_tr).score(X_te, y_te):.3f}")

hard = VotingClassifier(base, voting="hard").fit(X_tr, y_tr)
soft = VotingClassifier(base, voting="soft").fit(X_tr, y_tr)
stack = StackingClassifier(base, final_estimator=LogisticRegression(), cv=5).fit(X_tr, y_tr)
print("hard voting test accuracy:", round(hard.score(X_te, y_te), 3))
print("soft voting test accuracy:", round(soft.score(X_te, y_te), 3))
print("stacking test accuracy:   ", round(stack.score(X_te, y_te), 3))
print("meta-model weights (lr, knn, rf):", stack.final_estimator_.coef_.round(2))
```

Output:

```text
lr       test accuracy 0.959
knn      test accuracy 0.965
rf       test accuracy 0.953
hard voting test accuracy: 0.971
soft voting test accuracy: 0.959
stacking test accuracy:    0.965
meta-model weights (lr, knn, rf): [[3.55 2.57 2.49]]
```

## Quick questions

### Interview questions

**Q1. Why must the meta-model in stacking use out-of-fold predictions?**
Base models are over-confident on rows they trained on. A meta-model trained on those predictions would learn to trust them too much and fail on new data.

**Q2. What is the difference between hard and soft voting?**
Hard voting counts each model's predicted class. Soft voting averages predicted probabilities, which uses each model's confidence and usually works better if probabilities are calibrated.

**Q3. When does an ensemble of different models help most?**
When the models are individually good but make different (weakly correlated) errors.

### Check yourself

**1.** In stacking, the meta-model's inputs are...
(a) the raw features only (b) the base models' predictions (c) the test labels (d) random numbers

**2.** Soft voting averages...
(a) class labels (b) predicted probabilities (c) feature values (d) training errors

**3.** Stacking three nearly identical models usually...
(a) helps a lot (b) helps little (c) always hurts (d) removes overfitting

<details>
<summary><b>Answers</b></summary>

1. **(b) the base models' predictions.** It learns how to combine the base models.
2. **(b) predicted probabilities.** It uses confidence, not just the final class.
3. **(b) helps little.** There is no diversity to exploit.

</details>

---

Previous: [XGBoost, LightGBM and CatBoost](../04_XGBoost_LightGBM_CatBoost/README.md)
