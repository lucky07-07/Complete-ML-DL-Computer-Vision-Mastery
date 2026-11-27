# Shapley Values and SHAP

> **Time:** about 16 minutes · **Notebook:** [open the notebook](03_shap_values.ipynb)

## Meaning

**Shapley values** come from game theory. Think of the features as players in a team and the prediction as the prize. Each feature's **Shapley value** is its average **marginal contribution**: how much the prediction changes when that feature joins, averaged over every possible order in which features could join.

The values have a very useful property: **base value + sum of all Shapley values = the prediction**. The base value is the average prediction.

**SHAP** (SHapley Additive exPlanations) is the popular library and family of fast methods for computing them (TreeSHAP for tree models, KernelSHAP for any model).

## Why we need it

- Explains individual predictions: why was *this* loan rejected?
- The only attribution that is fair in a precise mathematical sense (efficiency, symmetry, dummy, additivity).
- Summed over many rows, it also gives a global picture of feature importance and direction.

## How it works

1. Choose a background dataset to stand in for "feature unknown".
2. For every coalition (subset) of features, compute the expected prediction using the example's values for the coalition and background values for the rest.
3. For each feature, average its marginal contributions over all coalitions, with the Shapley weights.
4. Display as a waterfall (one prediction) or a beeswarm or bar chart (many).

## Architecture

<!-- visual: ml-shapley -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/09_Model_Interpretability/03_SHAP_Values/) to play, pause, step and change the settings.

**Try this:** the lattice shows all 16 coalitions of 4 features and the model's average prediction for each, from { } (76.5, the base value) to all four (69.0, this house's prediction). Orange edges show every point where one feature joins. In the waterfall, size adds +16.9, distance subtracts −27.2, and 76.5 + 16.9 − 0.4 + 3.1 − 27.2 lands exactly on 69.0. Pick another house to explain.

## Input → output

| Input | Output |
|---|---|
| A trained model, one example to explain and a background dataset | One value per feature that adds up, with the base value, to the prediction |

## Formula

$$
\phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!\,(|F| - |S| - 1)!}{|F|!} \big[ v(S \cup \{j\}) - v(S) \big], \qquad \hat{f}(x) = \phi_0 + \sum_j \phi_j
$$

- $F$: the set of all features
- $S$: a coalition of features that does not include j
- $v(S)$: average prediction when only the features in S take the example's values
- $\phi_0$: base value: the average prediction

## When to use it

- Explaining single decisions (credit, medicine, insurance) to users or regulators.
- Debugging: finding which features push wrong predictions.
- Tree models (fast exact TreeSHAP); for other models KernelSHAP is slower and approximate.

## Example

The code below computes exact Shapley values by brute force (all 2⁴ = 16 coalitions) for a gradient-boosting model on 4 diabetes features, using a background sample. For the first patient, the base value is 151.3 and the prediction 197.4: bmi adds +22.3 and s5 adds +19.0, and the four values add up exactly to the prediction. Averaged over 40 patients, the mean absolute Shapley values rank s5 and bmi first, the same order as permutation importance.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Fair, additive explanations with a solid theory | Exact computation grows as 2ⁿ in the number of features |
| Local (one row) and global (many rows) views | Depends on the background data chosen |
| Fast exact algorithm for trees | Correlated features make the attributions harder to interpret |

## Common mistakes

- Treating Shapley values as causal effects.
- Using a tiny or unrepresentative background set.
- Reading the sign without the base value: "−27" means relative to the average prediction, not to zero.

## Python implementation

```python
import itertools, math
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance

data = load_diabetes()
cols = [2, 3, 8, 9]                          # bmi, bp, s5, s6
names = [data.feature_names[c] for c in cols]
X, y = data.data[:, cols], data.target
model = GradientBoostingRegressor(n_estimators=150, max_depth=3, random_state=0).fit(X, y)
background = X[np.random.default_rng(0).choice(len(X), 80, replace=False)]

def value(x, S):                              # average prediction with features in S fixed to x
    Z = background.copy(); Z[:, list(S)] = x[list(S)]
    return model.predict(Z).mean()

def shapley(x):
    d, phi = len(x), np.zeros(len(x))
    for j in range(d):
        others = [i for i in range(d) if i != j]
        for r in range(d):
            for S in itertools.combinations(others, r):
                w = math.factorial(r) * math.factorial(d - r - 1) / math.factorial(d)
                phi[j] += w * (value(x, S + (j,)) - value(x, S))
    return phi

x = X[0]
phi, base = shapley(x), value(x, ())
print("base value:", round(base, 2), " prediction:", round(model.predict([x])[0], 2))
for n, p in zip(names, phi):
    print(f"  {n:4s} {p:+7.2f}")
print("base + sum of Shapley values:", round(base + phi.sum(), 2))

mean_abs = np.mean([np.abs(shapley(X[i])) for i in range(40)], axis=0)
perm = permutation_importance(model, X, y, n_repeats=5, random_state=0).importances_mean
print("mean |Shapley| over 40 patients:", {n: round(float(v), 1) for n, v in zip(names, mean_abs)})
print("permutation importance:         ", {n: round(float(v), 3) for n, v in zip(names, perm)})
```

Output:

```text
base value: 151.26  prediction: 197.35
  bmi   +22.26
  bp     +2.28
  s5    +18.95
  s6     +2.59
base + sum of Shapley values: 197.35
mean |Shapley| over 40 patients: {'bmi': 19.1, 'bp': 9.6, 's5': 28.4, 's6': 9.3}
permutation importance:          {'bmi': 0.406, 'bp': 0.163, 's5': 0.424, 's6': 0.146}
```

## Quick questions

### Interview questions

**Q1. What does "efficiency" mean for Shapley values?**
The values of all features add up exactly to the prediction minus the base value, so the whole prediction is accounted for.

**Q2. Why is exact Shapley computation expensive?**
It needs the model's expected output for every subset of features: 2ⁿ coalitions for n features. TreeSHAP avoids this for tree models by exploiting the tree structure.

**Q3. SHAP or permutation importance?**
Permutation importance tells you how much the model's overall score relies on a feature. SHAP explains individual predictions (and, averaged, gives a global view including the direction of effects).

### Check yourself

**1.** Base value plus the sum of all Shapley values equals...
(a) 0 (b) the model's prediction for that row (c) the true label (d) the accuracy

**2.** With 10 features, exact Shapley needs how many coalitions?
(a) 10 (b) 100 (c) 1,024 (d) 3,628,800

**3.** A negative Shapley value for a feature means it...
(a) is useless (b) pushed this prediction below the base value (c) has a negative weight in every model (d) causes the outcome

<details>
<summary><b>Answers</b></summary>

1. **(b) the model's prediction for that row.** The efficiency property.
2. **(c) 1,024.** 2¹⁰ = 1,024 subsets.
3. **(b) pushed this prediction below the base value.** Contributions are relative to the average prediction.

</details>

---

Previous: [Partial Dependence and ICE Plots](../02_PDP_and_ICE/README.md)
