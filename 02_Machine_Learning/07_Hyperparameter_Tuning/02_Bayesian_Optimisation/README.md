# Bayesian Optimisation

> **Time:** about 15 minutes · **Notebook:** [open the notebook](02_bayesian_optimisation.ipynb)

## Meaning

**Bayesian optimisation** treats "validation error as a function of the hyperparameters" as an unknown, expensive function. After each trial it fits a cheap **surrogate model** (often a Gaussian process, or the tree-based TPE used by Optuna) that guesses the error everywhere and how unsure that guess is. An **acquisition function**, such as **expected improvement**, then picks the next trial: somewhere the guess is good (**exploitation**) or very uncertain (**exploration**).

*Analogy:* searching for the deepest point of a lake with a few soundings. Each measurement tells you where to drop the next line.

## Why we need it

- It needs far fewer trials than grid or random search when each trial is expensive (training a big model).
- It balances checking promising areas and exploring unknown ones automatically.
- Tools like Optuna make it a few lines of code.

## How it works

1. Run a few random trials to start.
2. Fit the surrogate to all (setting, score) pairs so far.
3. Maximise the acquisition function to choose the next setting.
4. Train and score that setting; add it to the history.
5. Repeat until the budget runs out; return the best setting found.

## Architecture

<!-- visual: ml-bayes-opt -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/07_Hyperparameter_Tuning/02_Bayesian_Optimisation/) to play, pause, step and change the settings.

**Try this:** step through the trials. The purple line is the surrogate's guess and the shaded band its uncertainty; the green curve below is the expected improvement, and the orange line marks where the next trial goes. Within about 10 trials the search reaches the true lowest error (0.2629) without evaluating every width.

## Input → output

| Input | Output |
|---|---|
| A search space, an objective (CV score) and a trial budget | The best setting found and the history of trials |

## Formula

$$
\text{EI}(x) = \mathbb{E}\big[\max(0,\; f_{\text{best}} - f(x))\big] = (f_{\text{best}} - \mu(x))\,\Phi(z) + \sigma(x)\,\varphi(z), \quad z = \frac{f_{\text{best}} - \mu(x)}{\sigma(x)}
$$

- $\mu(x), \sigma(x)$: surrogate's predicted error and its uncertainty at setting x
- $f_{\text{best}}$: lowest error seen so far
- $\Phi, \varphi$: standard normal CDF and density

## When to use it

- Each trial is expensive (minutes to hours).
- Up to roughly 20 hyperparameters, including mixed types (Optuna's TPE handles categories and conditional choices).
- Not worth it when trials are very cheap: random search is simpler.

## Example

The code below tunes a gradient-boosting classifier with Optuna's TPE sampler for 30 trials and compares it with random search for the same 30 trials on the breast-cancer data. TPE reaches 97.0% cross-validated accuracy, random sampling 96.7%: a small but typical gain, which grows when trials are more expensive and the space is larger.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Sample-efficient: good results with few trials | Sequential by nature (harder to parallelise) |
| Handles noisy objectives | Overhead per trial |
| Mature tools (Optuna, scikit-optimize, Ray Tune) | Gaussian-process surrogates struggle in very high dimensions |

## Common mistakes

- Giving it a tiny budget (fewer than ~20 trials) and expecting miracles.
- Searching linear ranges for log-scale parameters.
- Optimising the test score instead of a cross-validated one.

## Python implementation

```python
import numpy as np
import optuna
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

optuna.logging.set_verbosity(optuna.logging.WARNING)
X, y = load_breast_cancer(return_X_y=True)
cv = StratifiedKFold(3, shuffle=True, random_state=0)

def objective(trial):
    model = GradientBoostingClassifier(
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.5, log=True),
        max_depth=trial.suggest_int("max_depth", 1, 6),
        n_estimators=trial.suggest_int("n_estimators", 20, 200),
        subsample=trial.suggest_float("subsample", 0.5, 1.0), random_state=0)
    return cross_val_score(model, X, y, cv=cv).mean()

tpe = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
tpe.optimize(objective, n_trials=30)
print("TPE (Bayesian):  best CV accuracy", round(tpe.best_value, 4), "after 30 trials")

rnd = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0))
rnd.optimize(objective, n_trials=30)
print("random sampling: best CV accuracy", round(rnd.best_value, 4), "after 30 trials")
print("best TPE setting:", {k: round(v, 3) if isinstance(v, float) else v for k, v in tpe.best_params.items()})
```

Output:

```text
TPE (Bayesian):  best CV accuracy 0.9701 after 30 trials
random sampling: best CV accuracy 0.9666 after 30 trials
best TPE setting: {'learning_rate': 0.258, 'max_depth': 3, 'n_estimators': 169, 'subsample': 0.73}
```

## Quick questions

### Interview questions

**Q1. What is a surrogate model?**
A cheap model, such as a Gaussian process or TPE, that approximates the expensive objective (validation error as a function of the hyperparameters) and gives an uncertainty estimate.

**Q2. Explain exploration versus exploitation in this context.**
Exploitation tries settings near the current best guess; exploration tries settings where the surrogate is very uncertain. Expected improvement automatically trades off the two.

**Q3. When would you not use Bayesian optimisation?**
When trials are cheap and can run massively in parallel; random search is then simpler and nearly as good.

### Check yourself

**1.** Expected improvement is high where...
(a) the guess is bad and certain (b) the guess is good or very uncertain (c) trials have already been run (d) the parameter is zero

**2.** Optuna's default sampler is...
(a) grid (b) TPE (a Bayesian method) (c) gradient descent (d) k-means

**3.** Bayesian optimisation is most valuable when each trial is...
(a) very cheap (b) very expensive (c) deterministic (d) parallel

<details>
<summary><b>Answers</b></summary>

1. **(b) the guess is good or very uncertain.** Both can lead to improvement.
2. **(b) TPE (a Bayesian method).** Tree-structured Parzen Estimator.
3. **(b) very expensive.** It saves trials.

</details>

---

Previous: [Grid Search and Random Search](../01_Grid_and_Random_Search/README.md) · Next: [Successive Halving and Hyperband](../03_Successive_Halving/README.md)
