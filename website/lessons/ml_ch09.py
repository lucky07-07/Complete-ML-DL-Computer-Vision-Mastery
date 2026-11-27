"""Chapter 09: Model interpretability."""

CHAPTER = {
    "folder": "09_Model_Interpretability",
    "title": "09 - Model Interpretability",
    "intro": "Opening the black box: which features a model relies on (permutation importance), how a prediction changes when one feature changes (PDP and ICE), and how much each feature contributed to one particular prediction (Shapley values / SHAP).",
    "background": "Gradient boosting (chapter 03) is the model being explained.",
    "lessons": [
        {
            "slug": "01_Permutation_Importance",
            "title": "Permutation Importance",
            "line": "shuffle one column and measure how much the score drops",
            "time": 13,
            "meaning": "**Permutation importance** asks: how much does the model's score get worse if this feature becomes useless? It makes a feature useless by **shuffling** its column in the test (or validation) data, which breaks its link to the target while keeping realistic values. The drop in score is that feature's importance. Repeat the shuffle a few times and average.\n\n*Analogy:* finding out which player matters most to a team by replacing each one, in turn, with a random person from the crowd and watching how much worse the team plays.",
            "why": [
                "Works for any model, from linear regression to deep networks.",
                "Measured on held-out data, so it reflects what matters for generalisation, not memorisation.",
                "Easy to explain to non-experts.",
            ],
            "how": [
                "Train the model and compute the baseline score on validation or test data.",
                "For each feature: shuffle its column, re-score, record the drop.",
                "Repeat a few times with different shuffles; average and report the spread.",
                "Rank the features by average drop.",
            ],
            "visual": "ml-permutation-importance",
            "notice": "**Try this:** watch each column get shuffled in turn. Shuffling *size* wrecks the model (R² drops by more than 1); *distance* matters too (0.47). *noise* scores 0, as it should. Note *rooms*: it is almost a copy of size, so the model barely uses it and shuffling it costs only 0.001, even though rooms is strongly related to price.",
            "io": ("A trained model, held-out data and a score", "One importance value (score drop) per feature, with a spread"),
            "formula": "I_j = s - \\frac{1}{K}\\sum_{k=1}^{K} s_{k,j}",
            "symbols": [("s", "score on the original held-out data"), ("s_{k,j}", "score after the k-th shuffle of feature j"), ("K", "number of repeats")],
            "when": [
                "A first, model-agnostic look at which features a model uses.",
                "Checking for leakage: a surprisingly important feature is a warning sign.",
                "Not reliable alone when features are strongly correlated (importance gets shared or hidden).",
            ],
            "example": "On the diabetes dataset (code below), a random forest's built-in impurity importance ranks a column of pure random noise 6th of 11, above age, sex and four blood measurements. Permutation importance on the test set gives that noise column 0.004 ± 0.011, indistinguishable from 0, and puts s5 and bmi far ahead of everything else.",
            "pros": ["Model-agnostic", "Uses held-out data", "Simple and intuitive"],
            "cons": ["Correlated features hide each other's importance", "Shuffling can create unrealistic rows", "Needs many predictions (slow for big models)"],
            "mistakes": [
                "Computing it on training data, which rewards memorised features.",
                "Reading low importance as \"no relationship with the target\".",
                "Trusting impurity-based tree importances, which favour features with many unique values.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

data = load_diabetes()
rng = np.random.default_rng(0)
X = np.c_[data.data, rng.normal(size=len(data.target))]       # add a pure-noise column
names = list(data.feature_names) + ["NOISE"]
X_tr, X_te, y_tr, y_te = train_test_split(X, data.target, test_size=0.3, random_state=0)
rf = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1).fit(X_tr, y_tr)
print("test R2:", round(rf.score(X_te, y_te), 3))

# %%
imp = rf.feature_importances_
print("impurity importance (from training):", [(names[i], round(float(imp[i]), 3)) for i in np.argsort(-imp)])

# %%
perm = permutation_importance(rf, X_te, y_te, n_repeats=10, random_state=0, n_jobs=-1)
order = np.argsort(-perm.importances_mean)
for i in order:
    print(f"{names[i]:6s} {perm.importances_mean[i]:7.3f} +/- {perm.importances_std[i]:.3f}")''',
            "questions": [
                ("Why compute permutation importance on held-out data?", "On training data, a model that memorised a noise feature would appear to rely on it. Held-out data shows which features help on new examples."),
                ("What happens with two highly correlated features?", "Shuffling one barely hurts because the model can use the other, so both can look unimportant. Group them, or drop one and re-check."),
                ("Why are impurity-based importances in random forests biased?", "They are computed on training data and favour features with many possible split points (continuous or high-cardinality), even random ones."),
            ],
            "mcq": [
                ("Permutation importance shuffles...", ["the rows of the whole table", "one feature's column at a time", "the target only", "the model weights"], 1, "That breaks only that feature's link to the target."),
                ("A feature with importance close to 0...", ["has no relationship with the target", "is not used by the model (or is replaceable by another feature)", "must be removed", "causes leakage"], 1, "Correlated features can hide each other."),
                ("Permutation importance works with...", ["only linear models", "only trees", "any model", "only neural networks"], 2, "It only needs predictions and a score."),
            ],
        },
        {
            "slug": "02_PDP_and_ICE",
            "title": "Partial Dependence and ICE Plots",
            "line": "slide one feature and watch how the prediction changes",
            "time": 13,
            "meaning": "An **ICE curve** (individual conditional expectation) takes one example, keeps all of its features fixed except one, slides that one across its range, and plots the model's prediction. Draw one ICE curve for each of many examples, and their **average** is the **partial dependence plot (PDP)**.\n\n- The PDP shows the average effect of the feature.\n- The spread of ICE curves shows whether the effect is the same for everyone. Lines that fan out or cross mean the feature **interacts** with others.",
            "why": [
                "Shows the shape of an effect: straight, curved, a threshold or a plateau.",
                "Reveals interactions that a single importance number hides.",
                "Helps check that a model behaves sensibly (price should not rise when a house gets older, for example).",
            ],
            "how": [
                "Choose a feature and a grid of values across its range.",
                "For each example (ICE), set the feature to each grid value and predict.",
                "Average the curves for the PDP.",
                "Look at the ICE spread for interactions; centre the curves (c-ICE) to compare shapes.",
            ],
            "visual": "ml-pdp-ice",
            "notice": "**Try this:** start with one house (one ICE line), then 30. For *age*, the model has learned that small houses (blue) lose about twice as much value with age as big houses (orange): −7.6 versus −3.7 on average. The PDP (thick purple) shows only the average and hides that difference. Switch to *size* and *distance*: the lines are nearly parallel, so there is little interaction.",
            "io": ("A trained model, data, and one (or two) features", "A curve of the average prediction (PDP) and one curve per example (ICE)"),
            "formula": "\\text{ICE}_i(v) = \\hat{f}(v, x_{i,-j}), \\qquad \\text{PD}_j(v) = \\frac{1}{n}\\sum_{i=1}^{n} \\hat{f}(v, x_{i,-j})",
            "symbols": [("v", "the value we set feature j to"), ("x_{i,-j}", "all the other features of example i, unchanged"), ("\\hat{f}", "the trained model")],
            "when": [
                "Understanding the shape of the most important features' effects.",
                "Checking for interactions (ICE fan-out, or a 2-feature PDP).",
                "Careful with strongly correlated features: the plot then includes impossible combinations.",
            ],
            "example": "On the California housing data (code below), a gradient-boosting model's partial dependence on median income rises steadily (from −0.54 to +1.37 in the model's units of $100,000), while the curve for house age is almost flat. Across 200 districts, moving income from lowest to highest raises the prediction by 1.75 on average, but anywhere from 0.27 to 2.46 for individual districts: a strong interaction with the other features.",
            "pros": ["Model-agnostic and easy to read", "Shows shape, not just strength", "ICE reveals interactions"],
            "cons": ["Assumes the feature can change independently of the others", "PDP averages can hide opposite effects", "One or two features at a time"],
            "mistakes": [
                "Reading a flat PDP as \"no effect\" without checking ICE (effects can cancel).",
                "Interpreting PDP as causal: it describes the model, not the world.",
                "Using it on strongly correlated features without care.",
            ],
            "code": '''import numpy as np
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

# %%
ice = partial_dependence(model, X.iloc[:200], ["MedInc"], grid_resolution=6, kind="individual")["individual"][0]
change = ice[:, -1] - ice[:, 0]
print("ICE: change in prediction from lowest to highest income, over 200 districts")
print(f"  mean {change.mean():.2f}, min {change.min():.2f}, max {change.max():.2f}")''',
            "questions": [
                ("What does it mean if ICE curves cross each other?", "The feature's effect depends on the values of other features: there is an interaction."),
                ("Why can a PDP be misleading with correlated features?", "It sets the feature to values that, combined with the example's other features, may never occur in reality (a 10-room house with 1 bedroom), so the model is evaluated off its data."),
                ("Is a PDP a causal effect?", "No. It describes how the model's prediction responds, which reflects correlations the model learned, not necessarily cause and effect."),
            ],
            "mcq": [
                ("The PDP is...", ["the median ICE curve", "the average of the ICE curves", "the steepest ICE curve", "a histogram"], 1, "Averaged over all examples."),
                ("Parallel ICE curves suggest...", ["a strong interaction", "little interaction", "overfitting", "leakage"], 1, "The effect is the same for everyone."),
                ("An ICE curve varies...", ["all features at once", "one feature for one example", "the target", "the model's weights"], 1, "Everything else stays fixed."),
            ],
        },
        {
            "slug": "03_SHAP_Values",
            "title": "Shapley Values and SHAP",
            "line": "split one prediction fairly among the features that produced it",
            "time": 16,
            "meaning": "**Shapley values** come from game theory. Think of the features as players in a team and the prediction as the prize. Each feature's **Shapley value** is its average **marginal contribution**: how much the prediction changes when that feature joins, averaged over every possible order in which features could join.\n\nThe values have a very useful property: **base value + sum of all Shapley values = the prediction**. The base value is the average prediction.\n\n**SHAP** (SHapley Additive exPlanations) is the popular library and family of fast methods for computing them (TreeSHAP for tree models, KernelSHAP for any model).",
            "why": [
                "Explains individual predictions: why was *this* loan rejected?",
                "The only attribution that is fair in a precise mathematical sense (efficiency, symmetry, dummy, additivity).",
                "Summed over many rows, it also gives a global picture of feature importance and direction.",
            ],
            "how": [
                "Choose a background dataset to stand in for \"feature unknown\".",
                "For every coalition (subset) of features, compute the expected prediction using the example's values for the coalition and background values for the rest.",
                "For each feature, average its marginal contributions over all coalitions, with the Shapley weights.",
                "Display as a waterfall (one prediction) or a beeswarm or bar chart (many).",
            ],
            "visual": "ml-shapley",
            "notice": "**Try this:** the lattice shows all 16 coalitions of 4 features and the model's average prediction for each, from { } (76.5, the base value) to all four (69.0, this house's prediction). Orange edges show every point where one feature joins. In the waterfall, size adds +16.9, distance subtracts −27.2, and 76.5 + 16.9 − 0.4 + 3.1 − 27.2 lands exactly on 69.0. Pick another house to explain.",
            "io": ("A trained model, one example to explain and a background dataset", "One value per feature that adds up, with the base value, to the prediction"),
            "formula": "\\phi_j = \\sum_{S \\subseteq F \\setminus \\{j\\}} \\frac{|S|!\\,(|F| - |S| - 1)!}{|F|!} \\big[ v(S \\cup \\{j\\}) - v(S) \\big], \\qquad \\hat{f}(x) = \\phi_0 + \\sum_j \\phi_j",
            "symbols": [("F", "the set of all features"), ("S", "a coalition of features that does not include j"), ("v(S)", "average prediction when only the features in S take the example's values"), ("\\phi_0", "base value: the average prediction")],
            "when": [
                "Explaining single decisions (credit, medicine, insurance) to users or regulators.",
                "Debugging: finding which features push wrong predictions.",
                "Tree models (fast exact TreeSHAP); for other models KernelSHAP is slower and approximate.",
            ],
            "example": "The code below computes exact Shapley values by brute force (all 2⁴ = 16 coalitions) for a gradient-boosting model on 4 diabetes features, using a background sample. For the first patient, the base value is 151.3 and the prediction 197.4: bmi adds +22.3 and s5 adds +19.0, and the four values add up exactly to the prediction. Averaged over 40 patients, the mean absolute Shapley values rank s5 and bmi first, the same order as permutation importance.",
            "pros": ["Fair, additive explanations with a solid theory", "Local (one row) and global (many rows) views", "Fast exact algorithm for trees"],
            "cons": ["Exact computation grows as 2ⁿ in the number of features", "Depends on the background data chosen", "Correlated features make the attributions harder to interpret"],
            "mistakes": [
                "Treating Shapley values as causal effects.",
                "Using a tiny or unrepresentative background set.",
                "Reading the sign without the base value: \"−27\" means relative to the average prediction, not to zero.",
            ],
            "code": '''import itertools, math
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

# %%
x = X[0]
phi, base = shapley(x), value(x, ())
print("base value:", round(base, 2), " prediction:", round(model.predict([x])[0], 2))
for n, p in zip(names, phi):
    print(f"  {n:4s} {p:+7.2f}")
print("base + sum of Shapley values:", round(base + phi.sum(), 2))

# %%
mean_abs = np.mean([np.abs(shapley(X[i])) for i in range(40)], axis=0)
perm = permutation_importance(model, X, y, n_repeats=5, random_state=0).importances_mean
print("mean |Shapley| over 40 patients:", {n: round(float(v), 1) for n, v in zip(names, mean_abs)})
print("permutation importance:         ", {n: round(float(v), 3) for n, v in zip(names, perm)})''',
            "questions": [
                ("What does \"efficiency\" mean for Shapley values?", "The values of all features add up exactly to the prediction minus the base value, so the whole prediction is accounted for."),
                ("Why is exact Shapley computation expensive?", "It needs the model's expected output for every subset of features: 2ⁿ coalitions for n features. TreeSHAP avoids this for tree models by exploiting the tree structure."),
                ("SHAP or permutation importance?", "Permutation importance tells you how much the model's overall score relies on a feature. SHAP explains individual predictions (and, averaged, gives a global view including the direction of effects)."),
            ],
            "mcq": [
                ("Base value plus the sum of all Shapley values equals...", ["0", "the model's prediction for that row", "the true label", "the accuracy"], 1, "The efficiency property."),
                ("With 10 features, exact Shapley needs how many coalitions?", ["10", "100", "1,024", "3,628,800"], 2, "2¹⁰ = 1,024 subsets."),
                ("A negative Shapley value for a feature means it...", ["is useless", "pushed this prediction below the base value", "has a negative weight in every model", "causes the outcome"], 1, "Contributions are relative to the average prediction."),
            ],
        },
    ],
}
