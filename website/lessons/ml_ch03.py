"""Chapter 03: Ensemble learning."""

CHAPTER = {
    "folder": "03_Ensemble_Learning",
    "title": "03 - Ensemble Learning",
    "intro": "Combining many models into one stronger model: bagging and random forests, boosting (AdaBoost, gradient boosting, XGBoost, LightGBM, CatBoost), and voting and stacking.",
    "background": "Decision trees are the building block of most ensembles: see [Decision Trees](../02_Supervised_Learning/07_Decision_Trees/README.md).",
    "lessons": [
        {
            "slug": "01_Bagging_and_Random_Forest",
            "title": "Bagging, Random Forest and Extra Trees",
            "line": "many trees on different samples, combined by voting",
            "time": 16,
            "background": "[Decision Trees](../../02_Supervised_Learning/07_Decision_Trees/README.md)",
            "meaning": "An **ensemble** combines many models into one. **Bagging** (bootstrap aggregating) trains many copies of a model, each on a random **bootstrap sample** of the data (rows drawn with replacement), and averages their answers. A **random forest** is bagging with decision trees plus one extra trick: at each split, a tree may only consider a random subset of the features. **Extra Trees** go further and also pick the split thresholds at random.\n\n*Analogy:* ask 100 people to guess the number of sweets in a jar. Individual guesses are noisy, but the average is usually very close.",
            "why": [
                "Single deep trees overfit; averaging many different trees cancels out much of that noise (lower variance).",
                "Random forests work well with almost no tuning, on almost any table of data.",
                "The rows each tree did not see (out-of-bag rows) give a free validation score.",
            ],
            "how": [
                "Draw a bootstrap sample: n rows picked at random **with replacement** from the n training rows.",
                "Grow a deep tree on it; at each split, look only at a random subset of features (often √d of the d features).",
                "Repeat for hundreds of trees, each on its own sample.",
                "Predict: majority vote of the trees (classification) or their average (regression).",
            ],
            "visual": "ml-random-forest",
            "notice": "**Try this:** watch each small map: every tree sees a different sample (doubled dots were drawn twice) and draws a different, blocky boundary. In the *Vote* phase the big map shows the combined vote: smoother, and more accurate on test data than the average single tree. Hover the big map to see which trees vote for which colour. Set *number of trees* to 1 to see a lone tree again.",
            "io": ("A table of features and labels", "Many trees; a prediction by majority vote or average, with a vote share"),
            "formula": "\\hat y(x) = \\text{majority}\\{T_1(x), \\dots, T_B(x)\\} \\quad\\text{or}\\quad \\hat y(x) = \\frac{1}{B}\\sum_{b=1}^{B} T_b(x)",
            "symbols": [("T_b", "tree number b, trained on bootstrap sample b"), ("B", "number of trees (n_estimators)")],
            "when": [
                "A first strong model for tabular data, before trying boosting.",
                "Noisy data where a single tree overfits.",
                "When you want a quick, built-in estimate of feature importance and an out-of-bag score.",
            ],
            "example": "On the breast cancer dataset, a random forest of 300 trees reaches higher test accuracy than a single unpruned tree, without any tuning.",
            "pros": ["Strong accuracy with little tuning", "Hard to overfit by adding more trees", "Out-of-bag score and feature importances for free"],
            "cons": ["Slower and larger than one tree", "Less interpretable than one tree", "Cannot extrapolate beyond the training range in regression"],
            "mistakes": [
                "Expecting more trees to fix bias: if each tree is too shallow, the forest is too simple too.",
                "Trusting impurity-based feature importance blindly; it favours features with many unique values. Use permutation importance.",
                "Forgetting `random_state`, then being surprised by different results each run.",
            ],
            "code": '''from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, ExtraTreesClassifier

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

models = {
    "one deep tree": DecisionTreeClassifier(random_state=0),
    "bagging (300 trees)": BaggingClassifier(DecisionTreeClassifier(), n_estimators=300, random_state=0),
    "random forest (300)": RandomForestClassifier(n_estimators=300, random_state=0),
    "extra trees (300)": ExtraTreesClassifier(n_estimators=300, random_state=0),
}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    print(f"{name:22} test accuracy {m.score(X_te, y_te):.3f}")

# %%
# Out-of-bag score: each tree is checked on the rows it never saw
rf = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=0).fit(X_tr, y_tr)
print("out-of-bag accuracy:", round(rf.oob_score_, 3))

# %%
# A bootstrap sample contains about 63% of the distinct rows
import numpy as np
rng = np.random.default_rng(0)
idx = rng.integers(0, len(X_tr), len(X_tr))
print("distinct rows in one bootstrap sample:", round(len(np.unique(idx)) / len(X_tr), 3))''',
            "questions": [
                ("Why does a random forest pick a random subset of features at each split?", "To make the trees different from each other. If one feature is very strong, every bagged tree would split on it first and the trees would be nearly identical; averaging identical trees does not reduce variance."),
                ("What is the out-of-bag (OOB) score?", "Each tree is trained on a bootstrap sample that leaves out about 37% of the rows. Predicting each row using only the trees that did not see it gives a free validation estimate."),
                ("Does bagging reduce bias or variance?", "Mainly variance. It averages many high-variance models (deep trees). It does not make a too-simple model more expressive."),
            ],
            "mcq": [
                ("A bootstrap sample is drawn...", ["without replacement", "with replacement", "from the test set", "only from one class"], 1, "Some rows appear twice, some not at all."),
                ("Extra Trees differ from a random forest because they...", ["use no bootstrap and random thresholds", "use linear models", "need scaled features", "use boosting"], 0, "By default Extra Trees use the whole sample and random split thresholds."),
                ("Adding more trees to a random forest usually...", ["causes heavy overfitting", "stabilises the result and rarely hurts accuracy", "reduces training time", "removes the need for data"], 1, "More trees average more noise away; the cost is time."),
            ],
        },
        {
            "slug": "02_AdaBoost",
            "title": "AdaBoost",
            "line": "weak learners trained one after another, each focusing on the last one's mistakes",
            "time": 15,
            "meaning": "**Boosting** builds models **one after another**, each trying to fix the errors of the ones before. **AdaBoost** (adaptive boosting) uses very simple models, usually **stumps** (one-question trees). After each round it increases the **weight** of the examples that were misclassified, so the next stump pays more attention to them. The final prediction is a weighted vote, where more accurate stumps get bigger votes.",
            "why": [
                "Turns many weak learners (barely better than guessing) into a strong one.",
                "It was the first practical boosting method and explains the idea behind all modern boosting.",
                "Works well on clean data with simple base models.",
            ],
            "how": [
                "Give every training example the same weight.",
                "Train a stump that minimises the **weighted** error $e$.",
                "Give the stump a vote size $\\alpha = \\tfrac12 \\ln\\frac{1-e}{e}$.",
                "Increase the weights of the misclassified examples, decrease the others, and normalise.",
                "Repeat; the final model is the sign of the weighted sum of all stumps.",
            ],
            "visual": "ml-adaboost",
            "notice": "**Try this:** watch the dot sizes: points that the current stump gets wrong (red rings) grow before the next round. The list on the right shows each stump's question and its vote size α. The background map is the weighted vote so far: straight cuts add up to a round boundary.",
            "io": ("Labelled examples (labels +1 / −1)", "A sequence of stumps with vote sizes, and their weighted vote"),
            "formula": "F(x) = \\text{sign}\\Big(\\sum_{m=1}^{M} \\alpha_m h_m(x)\\Big), \\quad \\alpha_m = \\tfrac12\\ln\\frac{1-e_m}{e_m}, \\quad w_i \\leftarrow w_i\\, e^{-\\alpha_m y_i h_m(x_i)}",
            "symbols": [("h_m", "the stump from round m (outputs +1 or −1)"), ("e_m", "its weighted error"), ("\\alpha_m", "its vote size"), ("w_i", "weight of example i")],
            "when": [
                "Clean data with few outliers.",
                "As a teaching tool for boosting; in practice gradient boosting libraries usually win.",
                "Avoid with noisy labels: AdaBoost keeps increasing the weight of mislabelled points.",
            ],
            "example": "Face detection in early digital cameras (the Viola-Jones detector) used AdaBoost to combine thousands of very simple light/dark rectangle tests into a fast, accurate face finder.",
            "pros": ["Simple, with few settings", "Strong results from weak learners", "Shows which examples are hard"],
            "cons": ["Sensitive to noisy labels and outliers", "Sequential, so harder to parallelise", "Usually beaten by gradient boosting"],
            "mistakes": [
                "Using deep trees as base learners, which overfits quickly.",
                "Running too many rounds on noisy data.",
                "Forgetting that the learning rate and the number of rounds trade off against each other.",
            ],
            "code": '''from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier

X, y = make_circles(600, noise=0.1, factor=0.5, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

stump = DecisionTreeClassifier(max_depth=1).fit(X_tr, y_tr)
print("one stump, test accuracy:", round(stump.score(X_te, y_te), 3))

ada = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=200, random_state=0).fit(X_tr, y_tr)
for n, acc in enumerate(ada.staged_score(X_te, y_te), 1):
    if n in (1, 5, 20, 50, 200):
        print(f"AdaBoost with {n:3d} stumps: test accuracy {acc:.3f}")

# %%
print("first five vote sizes (alpha):", ada.estimator_weights_[:5].round(2))
print("first five weighted errors:   ", ada.estimator_errors_[:5].round(3))''',
            "questions": [
                ("How does AdaBoost decide how much each stump counts?", "By its weighted error: α = ½ ln((1−e)/e). A stump with low error gets a large α; one at 50% error gets α = 0."),
                ("Why is AdaBoost sensitive to label noise?", "A mislabelled point is misclassified again and again, so its weight keeps growing and later stumps waste effort trying to fit it."),
                ("What is the difference between bagging and boosting?", "Bagging trains models independently on resampled data and averages them (reduces variance). Boosting trains models in sequence, each correcting the previous ones (mainly reduces bias)."),
            ],
            "mcq": [
                ("After a round, AdaBoost increases the weight of examples that were...", ["classified correctly", "misclassified", "in the test set", "outliers only"], 1, "So the next learner focuses on them."),
                ("A stump with weighted error 0.5 gets vote size α equal to...", ["1", "0", "infinity", "0.5"], 1, "ln(1) = 0: it is no better than a coin flip."),
                ("AdaBoost's usual base learner is...", ["a deep tree", "a stump", "k-NN", "a neural network"], 1, "A one-split tree: a weak learner."),
            ],
        },
        {
            "slug": "03_Gradient_Boosting",
            "title": "Gradient Boosting",
            "line": "each new small tree predicts the errors that are left",
            "time": 17,
            "meaning": "**Gradient boosting** builds a model as a sum of small trees. It starts with a simple guess (the average). Then each new tree is trained to predict the **residuals**, the errors that are still left, and a small fraction of it (the **learning rate**) is added to the model. Step by step, the errors shrink. It is called *gradient* boosting because the residuals are the negative gradient of the squared-error loss, so each tree is a small step of gradient descent.",
            "why": [
                "It is the most accurate family of models for most tabular (spreadsheet-like) data.",
                "Works with any differentiable loss: squared error, log loss, ranking losses.",
                "Small learning rate + many trees gives smooth, strong fits.",
            ],
            "how": [
                "Start with a constant prediction: the mean of y.",
                "Compute the residuals $r_i = y_i - F(x_i)$.",
                "Fit a small regression tree to the residuals.",
                "Update $F(x) \\leftarrow F(x) + \\eta \\cdot \\text{tree}(x)$, where $\\eta$ is the learning rate.",
                "Repeat; stop when validation error stops improving.",
            ],
            "visual": "ml-gradient-boosting",
            "notice": "**Try this:** in the lower panel the red sticks are the residuals and the orange steps are the next tree, trained on them. Each round the purple model in the top panel moves a little towards the data. Set the *learning rate* to 1.00: training error falls fastest, but the test error ends higher than with 0.30. Smaller steps generalise better.",
            "io": ("Features and a target (numbers or classes)", "A sum of many small trees; a prediction"),
            "formula": "F_0(x) = \\bar y, \\qquad F_m(x) = F_{m-1}(x) + \\eta\\, h_m(x), \\quad h_m \\approx \\arg\\min_h \\sum_i \\big(r_{im} - h(x_i)\\big)^2, \\quad r_{im} = -\\frac{\\partial L(y_i, F)}{\\partial F}\\Big|_{F_{m-1}}",
            "symbols": [("F_m", "the model after m trees"), ("h_m", "tree number m, fitted to the residuals"), ("\\eta", "learning rate (shrinkage)"), ("r_{im}", "residual of example i: the negative gradient of the loss")],
            "when": [
                "Tabular data of almost any size: the default choice in industry and competitions.",
                "When you can afford some tuning (learning rate, number of trees, depth).",
                "Less suited to images, audio and text, where neural networks win.",
            ],
            "example": "Predicting diabetes progression from ten health measurements: gradient boosting with 300 shallow trees and learning rate 0.05 gives a better test R² than a single tree, and the staged test error shows where adding trees stops helping.",
            "pros": ["Top accuracy on tabular data", "Flexible loss functions", "Handles mixed feature types and non-linear effects"],
            "cons": ["Sequential: slower to train than a forest", "Several settings to tune", "Can overfit with too many trees or a high learning rate"],
            "mistakes": [
                "Using a high learning rate and many trees without early stopping.",
                "Tuning the number of trees on the test set.",
                "Using deep trees by default; depth 3 to 6 is usually enough.",
            ],
            "code": '''from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
import numpy as np

X, y = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
print("one tree (depth 3) test R^2:", round(r2_score(y_te, DecisionTreeRegressor(max_depth=3, random_state=0).fit(X_tr, y_tr).predict(X_te)), 3))

gb = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=2, random_state=0).fit(X_tr, y_tr)
test_r2 = [r2_score(y_te, p) for p in gb.staged_predict(X_te)]
for n in (1, 10, 50, 100, 300):
    print(f"gradient boosting with {n:3d} trees: test R^2 {test_r2[n - 1]:.3f}")
print("best number of trees on this split:", int(np.argmax(test_r2)) + 1)

# %%
# Boosting by hand: start at the mean, then fit trees to the residuals
F = np.full(len(y_tr), y_tr.mean())
for m in range(3):
    residual = y_tr - F
    tree = DecisionTreeRegressor(max_depth=2).fit(X_tr, residual)
    F += 0.5 * tree.predict(X_tr)
    print(f"after tree {m + 1}: training MSE {((y_tr - F) ** 2).mean():.1f}")''',
            "questions": [
                ("Why is it called gradient boosting?", "For a general loss, each tree is fitted to the negative gradient of the loss with respect to the current predictions. For squared error, that gradient is simply the residual, so the method is gradient descent in the space of functions."),
                ("What does the learning rate do in gradient boosting?", "It scales each tree's contribution. Smaller values need more trees but usually generalise better; it is the main defence against overfitting together with early stopping."),
                ("How is gradient boosting different from a random forest?", "A forest grows deep trees independently and averages them (reducing variance). Boosting grows shallow trees in sequence, each correcting the current model (reducing bias)."),
            ],
            "mcq": [
                ("In gradient boosting with squared error, each new tree is trained on...", ["the original labels", "the residuals", "random noise", "the test set"], 1, "Residuals are the negative gradient of squared error."),
                ("A typical gradient boosting tree is...", ["very deep", "shallow (depth 2 to 6)", "a single leaf", "a linear model"], 1, "Many shallow trees, added slowly."),
                ("Lowering the learning rate usually requires...", ["fewer trees", "more trees", "no validation", "deeper trees only"], 1, "Smaller steps need more of them."),
            ],
        },
        {
            "slug": "04_XGBoost_LightGBM_CatBoost",
            "title": "XGBoost, LightGBM and CatBoost",
            "line": "the three fast gradient boosting libraries and how they differ",
            "time": 16,
            "background": "[Gradient Boosting](../03_Gradient_Boosting/README.md)",
            "meaning": "**XGBoost**, **LightGBM** and **CatBoost** are fast, well-engineered gradient boosting libraries. All three build trees on the residual idea, add **regularisation** to each tree, and speed things up by sorting feature values into **bins** (histograms). They differ mainly in how they grow trees and handle categories:\n\n- **XGBoost** grows trees **level by level** (balanced) and penalises complex trees.\n- **LightGBM** grows trees **leaf by leaf**, always splitting the leaf with the largest gain, which is very fast on big data.\n- **CatBoost** handles **categorical features** natively with ordered target statistics and uses symmetric trees.",
            "why": [
                "They are much faster than basic gradient boosting and scale to millions of rows.",
                "Built-in regularisation, missing-value handling and early stopping.",
                "They win most competitions on tabular data.",
            ],
            "how": [
                "Bin each feature into a histogram (for example 255 bins), so split search is fast.",
                "Grow a tree: level-wise (XGBoost) or leaf-wise (LightGBM) or symmetric (CatBoost).",
                "Score each split by its gain in the regularised objective (gradient and hessian sums).",
                "Shrink the tree by the learning rate and add it to the model.",
                "Stop early when the validation score stops improving.",
            ],
            "visual": "ml-tree-growth",
            "notice": "**Try this:** both trees may make the same number of splits. Level-wise fills each level before going deeper; leaf-wise chases the biggest gain and grows lopsided. Compare the training errors as splits are added, and lower *number of splits allowed* to see the difference at small sizes.",
            "io": ("A table (numeric, missing and categorical values)", "A boosted tree ensemble with probabilities or numbers"),
            "formula": "\\text{Obj} = \\sum_i L(y_i, \\hat y_i) + \\sum_k \\Big(\\gamma T_k + \\tfrac12 \\lambda \\lVert w_k \\rVert^2\\Big), \\qquad \\text{gain} = \\tfrac12\\Big[\\tfrac{G_L^2}{H_L+\\lambda} + \\tfrac{G_R^2}{H_R+\\lambda} - \\tfrac{(G_L+G_R)^2}{H_L+H_R+\\lambda}\\Big] - \\gamma",
            "symbols": [("T_k", "number of leaves in tree k"), ("w_k", "leaf values of tree k"), ("G, H", "sums of gradients and second derivatives in a leaf"), ("\\gamma, \\lambda", "penalties for extra leaves and large leaf values")],
            "when": [
                "XGBoost: a robust default with many tuning options.",
                "LightGBM: very large datasets or when training speed matters most.",
                "CatBoost: many categorical columns (city, product ID) with little preprocessing.",
            ],
            "example": "On the breast cancer data, all three libraries reach a similar test accuracy (93% to 95%) with almost no tuning. On a real project with 10 million rows LightGBM is usually fastest, and with dozens of text categories CatBoost needs the least preparation.",
            "pros": ["Fast, scalable, accurate", "Regularisation and early stopping built in", "Handle missing values automatically"],
            "cons": ["Many hyperparameters", "Leaf-wise growth can overfit small data", "Less interpretable than a single tree"],
            "mistakes": [
                "Leaving `num_leaves` high in LightGBM on a small dataset.",
                "Label-encoding categories as numbers for XGBoost without thinking; consider CatBoost or one-hot encoding.",
                "Not using early stopping with a validation set.",
            ],
            "code": '''import warnings
warnings.filterwarnings("ignore")
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

models = {
    "XGBoost (level-wise)": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=0),
    "LightGBM (leaf-wise)": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=8, random_state=0, verbose=-1),
    "CatBoost (symmetric)": CatBoostClassifier(iterations=300, learning_rate=0.05, depth=3, random_seed=0, verbose=0),
}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    print(f"{name:22} test accuracy {m.score(X_te, y_te):.3f}")

# %%
# Early stopping: keep adding trees only while the validation score improves
X_a, X_val, y_a, y_val = train_test_split(X_tr, y_tr, test_size=0.25, stratify=y_tr, random_state=0)
xgb = XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=3, early_stopping_rounds=50, eval_metric="logloss", random_state=0)
xgb.fit(X_a, y_a, eval_set=[(X_val, y_val)], verbose=False)
print("trees kept by early stopping:", xgb.best_iteration + 1, " test accuracy:", round(xgb.score(X_te, y_te), 3))''',
            "questions": [
                ("What is the difference between level-wise and leaf-wise tree growth?", "Level-wise splits all leaves at one depth before going deeper, giving balanced trees. Leaf-wise always splits the single leaf with the largest gain, giving deeper, unbalanced trees that reduce loss faster but can overfit small data."),
                ("Why do these libraries bin features into histograms?", "Split search then only checks bin edges (for example 255) instead of every unique value, which is much faster and uses less memory, with almost no loss in accuracy."),
                ("Why is CatBoost good with categorical features?", "It encodes categories with ordered target statistics, computed only from earlier rows in a random order, which avoids the target leakage of naive mean-encoding."),
            ],
            "mcq": [
                ("Which library grows trees leaf-wise by default?", ["XGBoost", "LightGBM", "CatBoost", "scikit-learn's RandomForest"], 1, "LightGBM chooses the leaf with the largest gain."),
                ("In XGBoost's objective, λ penalises...", ["the number of rows", "large leaf values", "the learning rate", "missing values"], 1, "It is an L2 penalty on leaf weights."),
                ("Early stopping stops adding trees when...", ["training error is zero", "the validation score stops improving", "all features are used", "time runs out"], 1, "It picks the number of trees from validation data."),
            ],
        },
        {
            "slug": "05_Voting_and_Stacking",
            "title": "Voting and Stacking",
            "line": "combining different kinds of models",
            "time": 14,
            "meaning": "**Voting** combines several *different* models by majority vote (**hard voting**) or by averaging their probabilities (**soft voting**). **Stacking** goes one step further: a second-level model, the **meta-model**, learns *how much to trust* each base model, using their predictions as its inputs. To keep this honest, the meta-model is trained on **out-of-fold** predictions: predictions each base model made for rows it did not train on.",
            "why": [
                "Different model types make different mistakes; combining them cancels some out.",
                "Stacking learns the best combination instead of giving every model the same vote.",
                "A common final step in competitions and production systems.",
            ],
            "how": [
                "Choose diverse base models (for example a linear model, k-NN and a tree ensemble).",
                "Voting: predict with each and take the majority, or average probabilities.",
                "Stacking: split the training data into k folds; each base model predicts each fold after training on the others.",
                "Train the meta-model (often logistic regression) on these out-of-fold predictions.",
                "At prediction time: base models predict, then the meta-model combines.",
            ],
            "visual": "ml-stacking",
            "notice": "**Try this:** hover any map to compare the three base models' probabilities at the same point. In the *Compare* phase, look at the bars: here voting lands between the base models, while stacking learned to lean on the strongest model and matches or beats it.",
            "io": ("Predictions from several trained models", "One combined prediction"),
            "formula": "\\text{soft voting: } \\hat p(x) = \\frac{1}{M}\\sum_{m=1}^M p_m(x), \\qquad \\text{stacking: } \\hat p(x) = g\\big(p_1(x), \\dots, p_M(x)\\big)",
            "symbols": [("p_m(x)", "probability from base model m"), ("M", "number of base models"), ("g", "the meta-model, trained on out-of-fold predictions")],
            "when": [
                "You already have several good, different models and want the last bit of accuracy.",
                "Not when latency, simplicity or explainability matter more than a small gain.",
            ],
            "example": "On the breast cancer data, a stack of logistic regression, k-NN and a random forest with a logistic-regression meta-model scores at least as well as the best single model on the test set.",
            "pros": ["Often beats each single model", "Uses the strengths of different model types", "Stacking learns the weights"],
            "cons": ["More models to train and serve", "Harder to explain", "Gains are small when base models are similar"],
            "mistakes": [
                "Training the meta-model on in-sample predictions, which leaks and overfits.",
                "Stacking five copies of nearly the same model: no diversity, no gain.",
                "Mixing uncalibrated probabilities in soft voting.",
            ],
            "code": '''from sklearn.datasets import load_breast_cancer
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

# %%
hard = VotingClassifier(base, voting="hard").fit(X_tr, y_tr)
soft = VotingClassifier(base, voting="soft").fit(X_tr, y_tr)
stack = StackingClassifier(base, final_estimator=LogisticRegression(), cv=5).fit(X_tr, y_tr)
print("hard voting test accuracy:", round(hard.score(X_te, y_te), 3))
print("soft voting test accuracy:", round(soft.score(X_te, y_te), 3))
print("stacking test accuracy:   ", round(stack.score(X_te, y_te), 3))
print("meta-model weights (lr, knn, rf):", stack.final_estimator_.coef_.round(2))''',
            "questions": [
                ("Why must the meta-model in stacking use out-of-fold predictions?", "Base models are over-confident on rows they trained on. A meta-model trained on those predictions would learn to trust them too much and fail on new data."),
                ("What is the difference between hard and soft voting?", "Hard voting counts each model's predicted class. Soft voting averages predicted probabilities, which uses each model's confidence and usually works better if probabilities are calibrated."),
                ("When does an ensemble of different models help most?", "When the models are individually good but make different (weakly correlated) errors."),
            ],
            "mcq": [
                ("In stacking, the meta-model's inputs are...", ["the raw features only", "the base models' predictions", "the test labels", "random numbers"], 1, "It learns how to combine the base models."),
                ("Soft voting averages...", ["class labels", "predicted probabilities", "feature values", "training errors"], 1, "It uses confidence, not just the final class."),
                ("Stacking three nearly identical models usually...", ["helps a lot", "helps little", "always hurts", "removes overfitting"], 1, "There is no diversity to exploit."),
            ],
        },
    ],
}
