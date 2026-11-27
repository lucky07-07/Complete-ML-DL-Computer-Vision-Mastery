"""Chapter 08: Regularisation and optimisation."""

CHAPTER = {
    "folder": "08_Regularisation_and_Optimisation",
    "title": "08 - Regularisation and Optimisation",
    "intro": "How models are trained and kept from overfitting: batch, stochastic and mini-batch gradient descent (with momentum), ridge, lasso and elastic-net penalties, and early stopping.",
    "background": "Linear regression (chapter 02) and overfitting (chapter 01).",
    "lessons": [
        {
            "slug": "01_Gradient_Descent_Variants",
            "title": "Gradient Descent: Batch, Stochastic and Mini-batch",
            "line": "walk downhill on the loss, using all, one or a few rows per step",
            "time": 16,
            "meaning": "**Gradient descent** trains a model by repeatedly nudging its weights in the direction that lowers the loss fastest (the negative **gradient**). The **learning rate** sets the step size. The variants differ in how many rows they use to compute each step:\n\n- **Batch** GD: all rows. Accurate, smooth steps, but each step is expensive.\n- **Stochastic** GD (SGD): one random row. Very cheap, very noisy steps.\n- **Mini-batch** GD: a small batch (say 32 rows). The standard choice for neural networks.\n\n**Momentum** keeps a running average of past steps, like a ball rolling downhill, which smooths the zig-zag and speeds up progress along long valleys.\n\n*Analogy:* walking down a foggy hill. Batch GD surveys the whole hill before each step; SGD asks one random passer-by; mini-batch asks a small group.",
            "why": [
                "It is how almost every modern model is trained, from logistic regression to large neural networks.",
                "The choice of learning rate, batch size and momentum decides whether training converges, how fast, and how well.",
                "Mini-batches make training on huge datasets possible.",
            ],
            "how": [
                "Start from initial weights w.",
                "Pick a batch of rows (all, one, or a mini-batch).",
                "Compute the gradient of the loss on that batch.",
                "Update: v ← βv − η·gradient; w ← w + v (β = 0 means no momentum).",
                "Repeat for many steps (one **epoch** = one pass over all rows).",
            ],
            "visual": "ml-gd-variants",
            "notice": "**Try this:** all three start at the same corner of the loss landscape for fitting a line. Batch (blue) heads straight down; stochastic (orange) zig-zags; mini-batch (purple) is in between. After 60 steps all three are near the best loss of 0.161 (batch 0.172, mini-batch 0.169, SGD 0.199, still jittering). Raise the learning rate to 0.5: all three blow up. Add momentum 0.5 at learning rate 0.15: batch reaches the minimum.",
            "io": ("Training data, a model with weights, a loss, a learning rate and a batch size", "Trained weights (and a loss curve over steps)"),
            "formula": "v_{t+1} = \\beta v_t - \\eta \\, \\nabla_w L_B(w_t), \\qquad w_{t+1} = w_t + v_{t+1}",
            "symbols": [("\\eta", "learning rate (step size)"), ("\\beta", "momentum (0 = plain gradient descent)"), ("L_B", "loss averaged over the batch B of rows"), ("\\nabla_w", "gradient with respect to the weights")],
            "when": [
                "**Batch:** small datasets, or when you want exact, smooth convergence.",
                "**Mini-batch (32 to 512):** the default for neural networks and large data.",
                "**SGD (batch size 1):** online learning, where data arrives one example at a time.",
                "**Adam** and other adaptive methods: deep learning, where each weight gets its own step size.",
            ],
            "example": "The code below fits a linear regression with batch, stochastic and mini-batch gradient descent written in NumPy and prints the loss after each epoch, then compares with scikit-learn's SGDRegressor. Per epoch, batch GD takes 1 step, mini-batch 13 and SGD 400. After 10 epochs, SGD (0.157) and mini-batch (0.161) are close to the best loss of 0.152, while batch GD is still at 0.758: each of its steps is precise, but it has taken only 10 of them. scikit-learn's SGDRegressor, with a shrinking learning rate, lands on the exact slope and intercept.",
            "pros": ["Works for almost any differentiable model", "Mini-batches scale to huge data and use GPUs well", "SGD noise can help escape poor regions"],
            "cons": ["Learning rate must be tuned (too high diverges, too low crawls)", "Needs scaled features", "Can be slow on badly conditioned (long, narrow) loss valleys"],
            "mistakes": [
                "Not scaling features, which makes the loss valley long and narrow.",
                "Keeping a large constant learning rate with SGD, so it never settles: use a decaying schedule.",
                "Judging convergence from one noisy SGD step instead of the epoch loss.",
            ],
            "code": '''import numpy as np
from sklearn.linear_model import SGDRegressor

rng = np.random.default_rng(3)
x = rng.uniform(0, 2, 400)
y = 1.5 * x - 1 + rng.normal(0, 0.4, 400)
X = np.c_[x, np.ones_like(x)]                 # columns: slope, intercept
w_exact = np.linalg.lstsq(X, y, rcond=None)[0]
loss = lambda w: np.mean((X @ w - y) ** 2)
print("exact least-squares weights:", w_exact.round(3), " best loss", round(loss(w_exact), 4))

def train(batch, lr, epochs=10):
    w, out = np.array([-1.0, 3.5]), []
    for _ in range(epochs):
        idx = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            b = idx[s:s + batch]
            grad = 2 * X[b].T @ (X[b] @ w - y[b]) / len(b)
            w = w - lr * grad
        out.append(loss(w))
    return w, out

# %%
for name, batch, lr in [("batch (400 rows)", 400, 0.3), ("stochastic (1 row)", 1, 0.01), ("mini-batch (32 rows)", 32, 0.1)]:
    w, hist = train(batch, lr)
    print(f"{name:22s} loss per epoch: {np.round(hist[:5], 3)} ... final {hist[-1]:.4f}  weights {w.round(3)}")

# %%
sgd = SGDRegressor(learning_rate="invscaling", eta0=0.05, max_iter=50, tol=None, random_state=0).fit(x.reshape(-1, 1), y)
print("scikit-learn SGDRegressor: slope", sgd.coef_.round(3), "intercept", sgd.intercept_.round(3))''',
            "questions": [
                ("What happens if the learning rate is too large?", "Steps overshoot the minimum; the loss oscillates or grows without limit (diverges)."),
                ("Why use mini-batches instead of single examples?", "A mini-batch gradient is much less noisy than a single-row one, and it uses vectorised hardware (CPU SIMD, GPUs) efficiently, while still being far cheaper than a full-batch step."),
                ("What does momentum do?", "It accumulates past gradients, so consistent directions build up speed and oscillating directions cancel out. This speeds up progress along narrow valleys."),
            ],
            "mcq": [
                ("One epoch means...", ["one gradient step", "one pass over all training rows", "one mini-batch", "one model"], 1, "With batch size 32 and 3,200 rows, one epoch is 100 steps."),
                ("Which variant has the noisiest steps?", ["batch", "mini-batch", "stochastic (1 row)", "all the same"], 2, "One row is a very rough estimate of the full gradient."),
                ("Feature scaling helps gradient descent because...", ["it removes noise", "it makes the loss surface rounder, so steps point more directly at the minimum", "it reduces the number of rows", "it changes the labels"], 1, "Uneven scales create long, narrow valleys."),
            ],
        },
        {
            "slug": "02_Ridge_Lasso_Elastic_Net",
            "title": "Ridge, Lasso and Elastic Net",
            "line": "add a penalty on the size of the weights to stop overfitting",
            "time": 16,
            "meaning": "**Regularisation** adds a penalty to the loss for large weights, so the model prefers simpler explanations:\n\n- **Ridge (L2):** penalty λ·Σw². Shrinks every weight towards 0, never exactly to 0. Great with many correlated features.\n- **Lasso (L1):** penalty λ·Σ|w|. Pushes some weights to **exactly 0**, so it also selects features.\n- **Elastic net:** a mix of both. Selects features but keeps groups of correlated features together.\n\nThe strength λ (called `alpha` in scikit-learn) is a hyperparameter: λ = 0 is ordinary least squares; huge λ forces every weight to 0.",
            "why": [
                "Stops overfitting when there are many features or few rows.",
                "Makes weights stable when features are correlated.",
                "Lasso gives smaller, more explainable models.",
            ],
            "how": [
                "Standardise the features (the penalty treats every weight the same).",
                "Choose ridge, lasso or elastic net.",
                "Try a range of λ on a log scale with cross-validation (RidgeCV, LassoCV, ElasticNetCV).",
                "Pick the λ with the best validation error (or the simplest model within one standard error of it).",
            ],
            "visual": "ml-ridge-lasso",
            "notice": "**Try this:** scrub λ from small to large. Left: the solution is where the blue error ellipses touch the orange penalty shape. With lasso the diamond's corner lies on an axis, so one weight hits exactly 0. Right: the paths of all 8 weights. With lasso, the 4 noise features (dashed grey) drop to 0 early; switch to *ridge* and every weight only shrinks smoothly, none reaches 0 until λ is huge.",
            "io": ("Training data (standardised features) and a penalty strength λ", "A linear model with smaller, more stable weights (some exactly 0 for lasso)"),
            "formula": "\\min_w \\; \\frac{1}{2n}\\lVert y - Xw \\rVert^2 + \\lambda \\Big( \\alpha \\lVert w \\rVert_1 + \\frac{1-\\alpha}{2} \\lVert w \\rVert_2^2 \\Big)",
            "symbols": [("\\lambda", "penalty strength (alpha in scikit-learn)"), ("\\alpha", "mix: 1 = lasso, 0 = ridge, in between = elastic net (l1_ratio in scikit-learn)"), ("\\lVert w \\rVert_1, \\lVert w \\rVert_2^2", "sum of absolute weights; sum of squared weights")],
            "when": [
                "**Ridge:** many useful, correlated features; you want stability, not selection.",
                "**Lasso:** you believe only a few features matter and want them picked out.",
                "**Elastic net:** many correlated features and you still want sparsity.",
            ],
            "example": "On data with 100 features of which only 10 matter (code below), plain least squares fits the training data perfectly (R² 1.000) but scores only 0.648 on the test set. Ridge improves the test R² to 0.816. Lasso does far better here (0.977) because only 10 features matter: it keeps just 8 non-zero weights, 7 of them real features. Elastic net with a 50/50 mix keeps 99 weights and scores 0.803.",
            "pros": ["Simple, fast and very effective against overfitting", "Lasso performs feature selection", "Has a clear geometric and Bayesian meaning"],
            "cons": ["Needs scaled features", "λ must be tuned", "Lasso picks one feature from a correlated group fairly arbitrarily"],
            "mistakes": [
                "Forgetting to standardise, so features with small units are penalised more.",
                "Penalising the intercept (scikit-learn does not, by default).",
                "Reading lasso's zero weights as proof that a feature is useless: it may be correlated with a chosen one.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, ElasticNetCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y, true_w = make_regression(n_samples=150, n_features=100, n_informative=10, noise=20, coef=True, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, random_state=0)
alphas = np.logspace(-3, 3, 50)
models = {
    "least squares": LinearRegression(),
    "ridge": RidgeCV(alphas=alphas),
    "lasso": LassoCV(alphas=alphas, max_iter=20000, random_state=0),
    "elastic net": ElasticNetCV(alphas=alphas, l1_ratio=0.5, max_iter=20000, random_state=0),
}
for name, m in models.items():
    pipe = make_pipeline(StandardScaler(), m).fit(X_tr, y_tr)
    coef = pipe[-1].coef_
    print(f"{name:14s} train R2 {pipe.score(X_tr, y_tr):.3f}  test R2 {pipe.score(X_te, y_te):.3f}  non-zero weights {np.sum(np.abs(coef) > 1e-6):3d}")

# %%
lasso = make_pipeline(StandardScaler(), LassoCV(alphas=alphas, max_iter=20000, random_state=0)).fit(X_tr, y_tr)
chosen, real = set(np.flatnonzero(lasso[-1].coef_)), set(np.flatnonzero(true_w))
print("lasso alpha:", round(lasso[-1].alpha_, 3), "| real features found:", len(chosen & real), "of", len(real), "| extra features kept:", len(chosen - real))''',
            "questions": [
                ("Why does lasso give exact zeros but ridge does not?", "The L1 penalty's constraint region is a diamond with corners on the axes, and the loss contours usually first touch it at a corner, where some weights are 0. Ridge's circle has no corners."),
                ("What happens as λ goes to infinity?", "All weights are forced to 0, and the model predicts the mean of the target (the intercept)."),
                ("When prefer elastic net over lasso?", "When features are strongly correlated: lasso tends to pick one of a group at random, while elastic net keeps the group together and is more stable."),
            ],
            "mcq": [
                ("Which penalty can set weights to exactly 0?", ["L2 (ridge)", "L1 (lasso)", "neither", "only dropout"], 1, "The diamond's corners."),
                ("Increasing λ generally...", ["increases variance", "increases bias and lowers variance", "adds features", "removes the intercept"], 1, "A simpler, more constrained model."),
                ("Before ridge or lasso, you should...", ["one-hot encode the target", "standardise the features", "remove the intercept", "shuffle the labels"], 1, "So the penalty treats all weights fairly."),
            ],
        },
        {
            "slug": "03_Early_Stopping",
            "title": "Early Stopping",
            "line": "stop training at the moment validation error starts to rise",
            "time": 12,
            "meaning": "When a flexible model trains for a long time, it first learns the real pattern and then starts memorising the noise in the training data. Training error keeps falling while **validation error** turns up. **Early stopping** watches the validation error during training and stops when it has not improved for a number of checks called the **patience**, then restores the weights from the best check.\n\n*Analogy:* baking bread. You check it every few minutes and take it out when it stops getting better, before it burns.",
            "why": [
                "A simple, almost free form of regularisation.",
                "Saves training time.",
                "Standard for gradient boosting (XGBoost, LightGBM) and neural networks.",
            ],
            "how": [
                "Hold out a validation set (separate from the test set).",
                "After every epoch (or every few boosting rounds), compute the validation loss.",
                "Track the best value; if there is no improvement for `patience` checks, stop.",
                "Restore the weights (or number of trees) from the best check.",
            ],
            "visual": "ml-early-stopping",
            "notice": "**Try this:** a flexible curve (30 bumps) fits 20 noisy points. Early on it learns the wave and both errors fall. Later it wiggles through individual points: training error keeps falling, validation error rises. With patience 5, training stops at epoch 182 and the weights from epoch 74 are restored (green curve). Patience 1 stops almost immediately; patience 12 trains much longer before giving up.",
            "io": ("A training run, a validation set and a patience value", "The model from the epoch with the lowest validation error"),
            "formula": "t^* = \\arg\\min_{t \\le T_{\\text{stop}}} L_{\\text{val}}(w_t), \\qquad T_{\\text{stop}} = \\text{first } t \\text{ with no improvement in the last } p \\text{ checks}",
            "symbols": [("w_t", "the weights after check t"), ("L_{\\text{val}}", "validation loss"), ("p", "patience")],
            "when": [
                "Iterative training: neural networks, gradient boosting, SGD-trained linear models.",
                "When you do not know how many epochs or trees are enough.",
                "Combine with other regularisation (weight decay, dropout).",
            ],
            "example": "The code below trains scikit-learn's gradient boosting for up to 1,000 trees on noisy data. With n_iter_no_change=10 it stops after 53 trees instead of 1,000, and its test error is slightly lower (11.38 against 12.00), even though it held back 20% of the training rows for validation. The full model's test curve shows why: its error bottoms out after a few dozen trees and then creeps up as the extra trees fit noise.",
            "pros": ["Almost free: no extra model or penalty", "Saves time", "Easy to add to any iterative trainer"],
            "cons": ["Needs a validation set", "Noisy validation curves can trigger stops too early", "The patience and check interval are hyperparameters"],
            "mistakes": [
                "Using the test set to decide when to stop.",
                "Patience too small, so one noisy bump ends training.",
                "Not restoring the best weights and keeping the last (worse) ones.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import make_friedman1
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

X, y = make_friedman1(n_samples=1000, noise=3.0, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

full = GradientBoostingRegressor(n_estimators=1000, learning_rate=0.1, max_depth=4, random_state=0).fit(X_tr, y_tr)
early = GradientBoostingRegressor(n_estimators=1000, learning_rate=0.1, max_depth=4, random_state=0,
                                  validation_fraction=0.2, n_iter_no_change=10).fit(X_tr, y_tr)
print("trees used: full", full.n_estimators_, " early stopping", early.n_estimators_)
print(f"test MSE:   full {mean_squared_error(y_te, full.predict(X_te)):.2f}   early stopping {mean_squared_error(y_te, early.predict(X_te)):.2f}")

# %%
test_curve = [mean_squared_error(y_te, p) for p in full.staged_predict(X_te)]
best = int(np.argmin(test_curve)) + 1
print("test MSE after 10, 50, 200, 1000 trees:", [round(test_curve[i - 1], 2) for i in (10, 50, 200, 1000)])
print("(for illustration only) the test curve is lowest at", best, "trees")''',
            "questions": [
                ("Why is early stopping a form of regularisation?", "Stopping early limits how far the weights move from their starting values and how much detail the model can fit, much like a penalty on complexity."),
                ("What is patience, and how do you choose it?", "The number of checks without improvement that are allowed before stopping. Larger patience tolerates noisy validation curves; typical values are 5 to 20 epochs, or 10 to 50 boosting rounds."),
                ("Why restore the best weights?", "The last weights come from several checks after the best one, when validation error was already rising."),
            ],
            "mcq": [
                ("Early stopping watches...", ["training loss", "validation loss", "test accuracy", "the learning rate"], 1, "It is the signal of overfitting."),
                ("Training loss keeps falling while validation loss rises. This means...", ["underfitting", "overfitting", "a bug in the data", "perfect training"], 1, "The model is fitting noise."),
                ("XGBoost's early_stopping_rounds is an example of...", ["patience", "learning rate", "regularisation strength λ", "batch size"], 0, "Rounds allowed without improvement."),
            ],
        },
    ],
}
