"""Chapter 07: Hyperparameter tuning."""

CHAPTER = {
    "folder": "07_Hyperparameter_Tuning",
    "title": "07 - Hyperparameter Tuning",
    "intro": "Choosing the settings a model cannot learn by itself (tree depth, learning rate, regularisation strength) in a systematic way: grid and random search, Bayesian optimisation, and successive halving.",
    "background": "Cross-validation (chapter 06) is used to score every setting.",
    "lessons": [
        {
            "slug": "01_Grid_and_Random_Search",
            "title": "Grid Search and Random Search",
            "line": "try many settings, score each with cross-validation, keep the best",
            "time": 14,
            "meaning": "**Hyperparameters** are settings you choose before training: k in k-NN, the depth of a tree, the strength of regularisation. **Parameters** (weights, split thresholds) are learned from data; hyperparameters are not.\n\n- **Grid search** tries every combination from lists of values (for example 3 depths × 3 learning rates = 9 runs).\n- **Random search** samples a fixed number of combinations at random from ranges or distributions.\n\nEach candidate is scored by cross-validation, and the best one is refitted on all training data.",
            "why": [
                "Default settings are rarely the best for your data.",
                "A systematic search is reproducible and avoids tuning by gut feeling.",
                "Random search finds good settings with far fewer trials when only a few hyperparameters really matter, which is usually the case.",
            ],
            "how": [
                "Choose the hyperparameters and a range for each (use log scales for things like learning rate and regularisation).",
                "Grid: list values for each and try all combinations. Random: draw n combinations.",
                "Score each combination with k-fold cross-validation on the training set.",
                "Refit the best combination on all training data; report its score on the untouched test set.",
            ],
            "visual": "ml-grid-random",
            "notice": "**Try this:** the colour shows the real validation error of a kernel ridge model for every (λ, width) pair: the width matters a lot, λ hardly at all. With 9 trials the grid tries only 3 different widths (ticks on the right edge); random search tries 9. Raise the budget to 25: the grid still tries only 5 widths.",
            "io": ("A model, a search space of hyperparameters, a budget and a scoring rule", "The best hyperparameter setting, its cross-validated score, and a refitted model"),
            "formula": "\\lambda^* = \\arg\\min_{\\lambda \\in \\Lambda} \\; \\frac{1}{k}\\sum_{j=1}^{k} \\text{Loss}\\big(f_{\\lambda, -j},\\; D_j\\big)",
            "symbols": [("\\lambda", "one hyperparameter setting"), ("\\Lambda", "the set of settings tried (the grid or the random samples)"), ("f_{\\lambda,-j}", "the model trained with \\lambda on all folds except j")],
            "when": [
                "**Grid:** 1 or 2 hyperparameters with a few sensible values each.",
                "**Random:** 3 or more hyperparameters, or continuous ranges.",
                "For expensive models, prefer Bayesian optimisation or successive halving (next lessons).",
            ],
            "example": "Tuning an SVM on the digits dataset (code below): a 4 × 4 grid over C and gamma (16 settings) reaches 97.85% cross-validated accuracy; a random search with the same budget of 16 draws from log-uniform ranges reaches 97.93%, at a C and gamma the grid never tried. Checked once on the test set, the winners score 98.3% and 98.7%.",
            "pros": ["Simple and easy to parallelise", "Random search scales to many hyperparameters", "Works with any model and metric"],
            "cons": ["Grid cost grows exponentially with the number of hyperparameters", "Neither method learns from earlier trials", "Many trials on small data can overfit the validation folds"],
            "mistakes": [
                "Using a linear grid for parameters that vary over orders of magnitude (use 0.001, 0.01, 0.1, 1 …).",
                "Tuning on the test set, or reporting the best CV score as the final result.",
                "Leaving preprocessing outside the searched pipeline (leakage).",
            ],
            "code": '''import numpy as np
from scipy.stats import loguniform
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
pipe = make_pipeline(StandardScaler(), SVC())

grid = GridSearchCV(pipe, {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [1e-4, 1e-3, 1e-2, 1e-1]}, cv=3).fit(X_tr, y_tr)
print("grid search:   best CV accuracy", round(grid.best_score_, 4), grid.best_params_)

# %%
rand = RandomizedSearchCV(pipe, {"svc__C": loguniform(0.1, 100), "svc__gamma": loguniform(1e-4, 1e-1)},
                          n_iter=16, cv=3, random_state=0).fit(X_tr, y_tr)
best = {k: round(float(v), 5) for k, v in rand.best_params_.items()}
print("random search: best CV accuracy", round(rand.best_score_, 4), best)

# %%
print("test accuracy, grid winner:  ", round(grid.score(X_te, y_te), 4))
print("test accuracy, random winner:", round(rand.score(X_te, y_te), 4))''',
            "questions": [
                ("What is the difference between a parameter and a hyperparameter?", "Parameters (weights, split thresholds) are learned from the training data; hyperparameters (depth, learning rate, k) are chosen before training and control how learning happens."),
                ("Why does random search often beat grid search with the same budget?", "Usually only a few hyperparameters matter. A grid repeats the same few values of the important one, while random search tries a new value of every hyperparameter in each trial."),
                ("Why refit on all training data after the search?", "Cross-validation models were trained on only part of the data. Refitting the best setting on all training rows gives a slightly better final model."),
            ],
            "mcq": [
                ("A grid of 5 depths × 4 learning rates × 3 subsamples has how many settings?", ["12", "60", "20", "5"], 1, "5 × 4 × 3 = 60."),
                ("Which scale is best for searching a learning rate?", ["linear 0.1, 0.2, 0.3", "logarithmic 0.001, 0.01, 0.1", "only 0 and 1", "integers"], 1, "Its effect changes by orders of magnitude."),
                ("The final, reported performance should come from...", ["the best CV score", "the training score", "a test set never used in the search", "the grid size"], 2, "The search has already overfitted to its CV score a little."),
            ],
        },
        {
            "slug": "02_Bayesian_Optimisation",
            "title": "Bayesian Optimisation",
            "line": "learn from earlier trials to decide where to look next",
            "time": 15,
            "meaning": "**Bayesian optimisation** treats \"validation error as a function of the hyperparameters\" as an unknown, expensive function. After each trial it fits a cheap **surrogate model** (often a Gaussian process, or the tree-based TPE used by Optuna) that guesses the error everywhere and how unsure that guess is. An **acquisition function**, such as **expected improvement**, then picks the next trial: somewhere the guess is good (**exploitation**) or very uncertain (**exploration**).\n\n*Analogy:* searching for the deepest point of a lake with a few soundings. Each measurement tells you where to drop the next line.",
            "why": [
                "It needs far fewer trials than grid or random search when each trial is expensive (training a big model).",
                "It balances checking promising areas and exploring unknown ones automatically.",
                "Tools like Optuna make it a few lines of code.",
            ],
            "how": [
                "Run a few random trials to start.",
                "Fit the surrogate to all (setting, score) pairs so far.",
                "Maximise the acquisition function to choose the next setting.",
                "Train and score that setting; add it to the history.",
                "Repeat until the budget runs out; return the best setting found.",
            ],
            "visual": "ml-bayes-opt",
            "notice": "**Try this:** step through the trials. The purple line is the surrogate's guess and the shaded band its uncertainty; the green curve below is the expected improvement, and the orange line marks where the next trial goes. Within about 10 trials the search reaches the true lowest error (0.2629) without evaluating every width.",
            "io": ("A search space, an objective (CV score) and a trial budget", "The best setting found and the history of trials"),
            "formula": "\\text{EI}(x) = \\mathbb{E}\\big[\\max(0,\\; f_{\\text{best}} - f(x))\\big] = (f_{\\text{best}} - \\mu(x))\\,\\Phi(z) + \\sigma(x)\\,\\varphi(z), \\quad z = \\frac{f_{\\text{best}} - \\mu(x)}{\\sigma(x)}",
            "symbols": [("\\mu(x), \\sigma(x)", "surrogate's predicted error and its uncertainty at setting x"), ("f_{\\text{best}}", "lowest error seen so far"), ("\\Phi, \\varphi", "standard normal CDF and density")],
            "when": [
                "Each trial is expensive (minutes to hours).",
                "Up to roughly 20 hyperparameters, including mixed types (Optuna's TPE handles categories and conditional choices).",
                "Not worth it when trials are very cheap: random search is simpler.",
            ],
            "example": "The code below tunes a gradient-boosting classifier with Optuna's TPE sampler for 30 trials and compares it with random search for the same 30 trials on the breast-cancer data. TPE reaches 97.0% cross-validated accuracy, random sampling 96.7%: a small but typical gain, which grows when trials are more expensive and the space is larger.",
            "pros": ["Sample-efficient: good results with few trials", "Handles noisy objectives", "Mature tools (Optuna, scikit-optimize, Ray Tune)"],
            "cons": ["Sequential by nature (harder to parallelise)", "Overhead per trial", "Gaussian-process surrogates struggle in very high dimensions"],
            "mistakes": [
                "Giving it a tiny budget (fewer than ~20 trials) and expecting miracles.",
                "Searching linear ranges for log-scale parameters.",
                "Optimising the test score instead of a cross-validated one.",
            ],
            "code": '''import numpy as np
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

# %%
rnd = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0))
rnd.optimize(objective, n_trials=30)
print("random sampling: best CV accuracy", round(rnd.best_value, 4), "after 30 trials")
print("best TPE setting:", {k: round(v, 3) if isinstance(v, float) else v for k, v in tpe.best_params.items()})''',
            "questions": [
                ("What is a surrogate model?", "A cheap model, such as a Gaussian process or TPE, that approximates the expensive objective (validation error as a function of the hyperparameters) and gives an uncertainty estimate."),
                ("Explain exploration versus exploitation in this context.", "Exploitation tries settings near the current best guess; exploration tries settings where the surrogate is very uncertain. Expected improvement automatically trades off the two."),
                ("When would you not use Bayesian optimisation?", "When trials are cheap and can run massively in parallel; random search is then simpler and nearly as good."),
            ],
            "mcq": [
                ("Expected improvement is high where...", ["the guess is bad and certain", "the guess is good or very uncertain", "trials have already been run", "the parameter is zero"], 1, "Both can lead to improvement."),
                ("Optuna's default sampler is...", ["grid", "TPE (a Bayesian method)", "gradient descent", "k-means"], 1, "Tree-structured Parzen Estimator."),
                ("Bayesian optimisation is most valuable when each trial is...", ["very cheap", "very expensive", "deterministic", "parallel"], 1, "It saves trials."),
            ],
        },
        {
            "slug": "03_Successive_Halving",
            "title": "Successive Halving and Hyperband",
            "line": "give every setting a small budget, keep the best, repeat with more",
            "time": 13,
            "meaning": "Most bad settings look bad early. **Successive halving** starts many settings with a small **budget** (few training steps, few trees or a small sample of the data), keeps the best fraction (for example one third), multiplies the budget, and repeats until one setting is left. **Hyperband** runs several halving brackets with different starting budgets, to protect slow starters.\n\n*Analogy:* a talent show. Everyone gets 30 seconds in round one; the best third get 2 minutes in round two; the finalists perform the full song.",
            "why": [
                "It spends most of the compute on promising settings.",
                "Often 5 to 10 times cheaper than training every setting fully.",
                "Built into scikit-learn (HalvingGridSearchCV, HalvingRandomSearchCV), Optuna (pruners) and Ray Tune.",
            ],
            "how": [
                "Pick n settings and a minimum budget r.",
                "Train all of them with budget r and score them on validation data.",
                "Keep the top 1/η (for example η = 3), multiply the budget by η.",
                "Repeat until one setting (or the budget limit) is reached.",
            ],
            "visual": "ml-successive-halving",
            "notice": "**Try this:** 27 settings of a logistic regression each train for 3 steps; the 9 best continue to 9 steps, 3 to 27 and 1 to 81. Faded curves were stopped. The bar on the right shows the compute used: 243 steps instead of 2,187, and the winner's validation loss is within about 1% of the best of the full search.",
            "io": ("Many candidate settings, a minimum and maximum budget, and a keep ratio", "The best setting, found with much less total compute"),
            "formula": "n_{i+1} = \\left\\lfloor \\frac{n_i}{\\eta} \\right\\rfloor, \\qquad r_{i+1} = \\eta \\, r_i",
            "symbols": [("n_i", "settings still running in round i"), ("r_i", "budget per setting in round i (steps, trees, samples)"), ("\\eta", "the cut factor, often 3")],
            "when": [
                "Training is iterative or can use a subsample, so a small budget is meaningful.",
                "Many candidate settings and limited compute.",
                "Avoid when early performance says little about final performance.",
            ],
            "example": "The code below compares an exhaustive grid of 48 random-forest settings with HalvingGridSearchCV, which uses the number of training samples as the budget. Halving starts all 48 settings on about 300 rows, keeps 16 on about 900, 6 on about 2,700 and only 2 on all 8,000. It picks the same winner as the full grid, several times faster (the exact timing depends on your machine).",
            "pros": ["Large compute savings", "Easy to use in scikit-learn and Optuna", "Combines with random or Bayesian search"],
            "cons": ["Can drop settings that start slowly but finish best", "Needs a meaningful small budget", "Results depend on the cut factor and minimum budget"],
            "mistakes": [
                "Using a minimum budget so small that every score is just noise.",
                "Using it for models whose early learning curves are misleading (for example very low learning rates).",
                "Forgetting that the final winner still needs an honest test-set check.",
            ],
            "code": '''import time
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import GridSearchCV, HalvingGridSearchCV

X, y = make_classification(n_samples=8000, n_features=20, n_informative=6, random_state=0)
grid = {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 5, 20], "max_features": ["sqrt", 0.5, 1.0, 0.2]}
rf = RandomForestClassifier(n_estimators=40, random_state=0)

t = time.perf_counter(); full = GridSearchCV(rf, grid, cv=3, n_jobs=-1).fit(X, y); t_full = time.perf_counter() - t
print(f"full grid:  {len(full.cv_results_['params'])} settings x 3 folds, best CV {full.best_score_:.4f}, {t_full:.1f} s")

# %%
t = time.perf_counter(); half = HalvingGridSearchCV(rf, grid, cv=3, factor=3, random_state=0, n_jobs=-1).fit(X, y); t_half = time.perf_counter() - t
print(f"halving:    rounds {half.n_iterations_}, settings per round {list(half.n_candidates_)}, samples per round {list(half.n_resources_)}")
print(f"            best CV {half.best_score_:.4f}, {t_half:.1f} s  ({t_full / t_half:.1f}x faster)")
print("full-grid winner:", full.best_params_)
print("halving winner:  ", half.best_params_)''',
            "questions": [
                ("What counts as \"budget\" in successive halving?", "Anything that makes training cheaper but still informative: training epochs, number of trees in boosting, or the number of training samples."),
                ("What problem does Hyperband solve?", "Plain halving must guess how many settings to start with versus how much budget each gets. Hyperband runs several brackets with different trade-offs, so slow-starting settings get a chance."),
                ("How do Optuna pruners relate to this?", "A pruner stops a trial early when its intermediate score is worse than others at the same step; the SuccessiveHalvingPruner and HyperbandPruner implement exactly these ideas."),
            ],
            "mcq": [
                ("With 27 settings and η = 3, how many reach the third round?", ["9", "3", "1", "27"], 1, "27 → 9 → 3."),
                ("The main risk of successive halving is...", ["using too much compute", "dropping a slow starter that would have won", "overfitting the test set", "needing GPUs"], 1, "Early scores can mislead."),
                ("In HalvingGridSearchCV, the default budget is...", ["the number of training samples", "the number of features", "the learning rate", "the test size"], 0, "It grows the sample size each round."),
            ],
        },
    ],
}
