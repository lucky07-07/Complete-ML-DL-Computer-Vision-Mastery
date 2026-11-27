# Successive Halving and Hyperband

> **Time:** about 13 minutes · **Notebook:** [open the notebook](03_successive_halving.ipynb)

## Meaning

Most bad settings look bad early. **Successive halving** starts many settings with a small **budget** (few training steps, few trees or a small sample of the data), keeps the best fraction (for example one third), multiplies the budget, and repeats until one setting is left. **Hyperband** runs several halving brackets with different starting budgets, to protect slow starters.

*Analogy:* a talent show. Everyone gets 30 seconds in round one; the best third get 2 minutes in round two; the finalists perform the full song.

## Why we need it

- It spends most of the compute on promising settings.
- Often 5 to 10 times cheaper than training every setting fully.
- Built into scikit-learn (HalvingGridSearchCV, HalvingRandomSearchCV), Optuna (pruners) and Ray Tune.

## How it works

1. Pick n settings and a minimum budget r.
2. Train all of them with budget r and score them on validation data.
3. Keep the top 1/η (for example η = 3), multiply the budget by η.
4. Repeat until one setting (or the budget limit) is reached.

## Architecture

<!-- visual: ml-successive-halving -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/07_Hyperparameter_Tuning/03_Successive_Halving/) to play, pause, step and change the settings.

**Try this:** 27 settings of a logistic regression each train for 3 steps; the 9 best continue to 9 steps, 3 to 27 and 1 to 81. Faded curves were stopped. The bar on the right shows the compute used: 243 steps instead of 2,187, and the winner's validation loss is within about 1% of the best of the full search.

## Input → output

| Input | Output |
|---|---|
| Many candidate settings, a minimum and maximum budget, and a keep ratio | The best setting, found with much less total compute |

## Formula

$$
n_{i+1} = \left\lfloor \frac{n_i}{\eta} \right\rfloor, \qquad r_{i+1} = \eta \, r_i
$$

- $n_i$: settings still running in round i
- $r_i$: budget per setting in round i (steps, trees, samples)
- $\eta$: the cut factor, often 3

## When to use it

- Training is iterative or can use a subsample, so a small budget is meaningful.
- Many candidate settings and limited compute.
- Avoid when early performance says little about final performance.

## Example

The code below compares an exhaustive grid of 48 random-forest settings with HalvingGridSearchCV, which uses the number of training samples as the budget. Halving starts all 48 settings on about 300 rows, keeps 16 on about 900, 6 on about 2,700 and only 2 on all 8,000. It picks the same winner as the full grid, several times faster (the exact timing depends on your machine).

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Large compute savings | Can drop settings that start slowly but finish best |
| Easy to use in scikit-learn and Optuna | Needs a meaningful small budget |
| Combines with random or Bayesian search | Results depend on the cut factor and minimum budget |

## Common mistakes

- Using a minimum budget so small that every score is just noise.
- Using it for models whose early learning curves are misleading (for example very low learning rates).
- Forgetting that the final winner still needs an honest test-set check.

## Python implementation

```python
import time
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import GridSearchCV, HalvingGridSearchCV

X, y = make_classification(n_samples=8000, n_features=20, n_informative=6, random_state=0)
grid = {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 5, 20], "max_features": ["sqrt", 0.5, 1.0, 0.2]}
rf = RandomForestClassifier(n_estimators=40, random_state=0)

t = time.perf_counter(); full = GridSearchCV(rf, grid, cv=3, n_jobs=-1).fit(X, y); t_full = time.perf_counter() - t
print(f"full grid:  {len(full.cv_results_['params'])} settings x 3 folds, best CV {full.best_score_:.4f}, {t_full:.1f} s")

t = time.perf_counter(); half = HalvingGridSearchCV(rf, grid, cv=3, factor=3, random_state=0, n_jobs=-1).fit(X, y); t_half = time.perf_counter() - t
print(f"halving:    rounds {half.n_iterations_}, settings per round {list(half.n_candidates_)}, samples per round {list(half.n_resources_)}")
print(f"            best CV {half.best_score_:.4f}, {t_half:.1f} s  ({t_full / t_half:.1f}x faster)")
print("full-grid winner:", full.best_params_)
print("halving winner:  ", half.best_params_)
```

Output:

```text
full grid:  48 settings x 3 folds, best CV 0.9345, 35.3 s
halving:    rounds 4, settings per round [48, 16, 6, 2], samples per round [296, 888, 2664, 7992]
            best CV 0.9324, 8.7 s  (4.1x faster)
full-grid winner: {'max_depth': None, 'max_features': 0.5, 'min_samples_leaf': 1}
halving winner:   {'max_depth': None, 'max_features': 0.5, 'min_samples_leaf': 1}
```

## Quick questions

### Interview questions

**Q1. What counts as "budget" in successive halving?**
Anything that makes training cheaper but still informative: training epochs, number of trees in boosting, or the number of training samples.

**Q2. What problem does Hyperband solve?**
Plain halving must guess how many settings to start with versus how much budget each gets. Hyperband runs several brackets with different trade-offs, so slow-starting settings get a chance.

**Q3. How do Optuna pruners relate to this?**
A pruner stops a trial early when its intermediate score is worse than others at the same step; the SuccessiveHalvingPruner and HyperbandPruner implement exactly these ideas.

### Check yourself

**1.** With 27 settings and η = 3, how many reach the third round?
(a) 9 (b) 3 (c) 1 (d) 27

**2.** The main risk of successive halving is...
(a) using too much compute (b) dropping a slow starter that would have won (c) overfitting the test set (d) needing GPUs

**3.** In HalvingGridSearchCV, the default budget is...
(a) the number of training samples (b) the number of features (c) the learning rate (d) the test size

<details>
<summary><b>Answers</b></summary>

1. **(b) 3.** 27 → 9 → 3.
2. **(b) dropping a slow starter that would have won.** Early scores can mislead.
3. **(a) the number of training samples.** It grows the sample size each round.

</details>

---

Previous: [Bayesian Optimisation](../02_Bayesian_Optimisation/README.md)
