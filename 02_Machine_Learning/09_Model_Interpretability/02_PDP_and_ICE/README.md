# Partial Dependence and ICE Plots

> **Time:** about 13 minutes · **Notebook:** [open the notebook](02_pdp_and_ice.ipynb)

## Meaning

An **ICE curve** (individual conditional expectation) takes one example, keeps all of its features fixed except one, slides that one across its range, and plots the model's prediction. Draw one ICE curve for each of many examples, and their **average** is the **partial dependence plot (PDP)**.

- The PDP shows the average effect of the feature.
- The spread of ICE curves shows whether the effect is the same for everyone. Lines that fan out or cross mean the feature **interacts** with others.

## Why we need it

- Shows the shape of an effect: straight, curved, a threshold or a plateau.
- Reveals interactions that a single importance number hides.
- Helps check that a model behaves sensibly (price should not rise when a house gets older, for example).

## How it works

1. Choose a feature and a grid of values across its range.
2. For each example (ICE), set the feature to each grid value and predict.
3. Average the curves for the PDP.
4. Look at the ICE spread for interactions; centre the curves (c-ICE) to compare shapes.

## Architecture

<!-- visual: ml-pdp-ice -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/09_Model_Interpretability/02_PDP_and_ICE/) to play, pause, step and change the settings.

**Try this:** start with one house (one ICE line), then 30. For *age*, the model has learned that small houses (blue) lose about twice as much value with age as big houses (orange): −7.6 versus −3.7 on average. The PDP (thick purple) shows only the average and hides that difference. Switch to *size* and *distance*: the lines are nearly parallel, so there is little interaction.

## Input → output

| Input | Output |
|---|---|
| A trained model, data, and one (or two) features | A curve of the average prediction (PDP) and one curve per example (ICE) |

## Formula

$$
\text{ICE}_i(v) = \hat{f}(v, x_{i,-j}), \qquad \text{PD}_j(v) = \frac{1}{n}\sum_{i=1}^{n} \hat{f}(v, x_{i,-j})
$$

- $v$: the value we set feature j to
- $x_{i,-j}$: all the other features of example i, unchanged
- $\hat{f}$: the trained model

## When to use it

- Understanding the shape of the most important features' effects.
- Checking for interactions (ICE fan-out, or a 2-feature PDP).
- Careful with strongly correlated features: the plot then includes impossible combinations.

## Example

On the California housing data (code below), a gradient-boosting model's partial dependence on median income rises steadily (from −0.54 to +1.37 in the model's units of $100,000), while the curve for house age is almost flat. Across 200 districts, moving income from lowest to highest raises the prediction by 1.75 on average, but anywhere from 0.27 to 2.46 for individual districts: a strong interaction with the other features.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Model-agnostic and easy to read | Assumes the feature can change independently of the others |
| Shows shape, not just strength | PDP averages can hide opposite effects |
| ICE reveals interactions | One or two features at a time |

## Common mistakes

- Reading a flat PDP as "no effect" without checking ICE (effects can cancel).
- Interpreting PDP as causal: it describes the model, not the world.
- Using it on strongly correlated features without care.

## Python implementation

```python
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import partial_dependence

X, y = fetch_california_housing(return_X_y=True, as_frame=True)
X, y = X.iloc[:5000], y.iloc[:5000]
model = HistGradientBoostingRegressor(random_state=0).fit(X, y)

for feat in ["MedInc", "HouseAge"]:
    pd_ = partial_dependence(model, X, [feat], grid_resolution=6, kind="average")
    grid = pd_["grid_values"][0]
    print(f"PDP for {feat}:")
    print("  values:     ", np.round(grid, 1))
    print("  prediction: ", np.round(pd_["average"][0], 2))

ice = partial_dependence(model, X.iloc[:200], ["MedInc"], grid_resolution=6, kind="individual")["individual"][0]
change = ice[:, -1] - ice[:, 0]
print("ICE: change in prediction from lowest to highest income, over 200 districts")
print(f"  mean {change.mean():.2f}, min {change.min():.2f}, max {change.max():.2f}")
```

Output:

```text
PDP for MedInc:
  values:      [1.4 2.5 3.6 4.7 5.8 6.9]
  prediction:  [-0.54 -0.35 -0.04  0.33  0.81  1.37]
PDP for HouseAge:
  values:      [10.  18.4 26.8 35.2 43.6 52. ]
  prediction:  [ 0.   -0.    0.03 -0.01 -0.03  0.03]
ICE: change in prediction from lowest to highest income, over 200 districts
  mean 1.75, min 0.27, max 2.46
```

## Quick questions

### Interview questions

**Q1. What does it mean if ICE curves cross each other?**
The feature's effect depends on the values of other features: there is an interaction.

**Q2. Why can a PDP be misleading with correlated features?**
It sets the feature to values that, combined with the example's other features, may never occur in reality (a 10-room house with 1 bedroom), so the model is evaluated off its data.

**Q3. Is a PDP a causal effect?**
No. It describes how the model's prediction responds, which reflects correlations the model learned, not necessarily cause and effect.

### Check yourself

**1.** The PDP is...
(a) the median ICE curve (b) the average of the ICE curves (c) the steepest ICE curve (d) a histogram

**2.** Parallel ICE curves suggest...
(a) a strong interaction (b) little interaction (c) overfitting (d) leakage

**3.** An ICE curve varies...
(a) all features at once (b) one feature for one example (c) the target (d) the model's weights

<details>
<summary><b>Answers</b></summary>

1. **(b) the average of the ICE curves.** Averaged over all examples.
2. **(b) little interaction.** The effect is the same for everyone.
3. **(b) one feature for one example.** Everything else stays fixed.

</details>

---

Previous: [Permutation Importance](../01_Permutation_Importance/README.md) · Next: [Shapley Values and SHAP](../03_SHAP_Values/README.md)
