"""Chapter 02: Supervised learning."""

CHAPTER = {
    "folder": "02_Supervised_Learning",
    "title": "02 - Supervised Learning",
    "intro": "Learning from labelled examples: lines and curves for numbers (regression), and probability, neighbours, Bayes, margins and trees for categories (classification).",
    "lessons": [
        {
            "slug": "01_Linear_Regression",
            "title": "Linear Regression",
            "line": "the straight line with the smallest squared errors",
            "time": 16,
            "background": "[Graphs and coordinates](../../../00_Mathematics/01_Algebra/03_Graphs_and_Coordinates/README.md)",
            "meaning": "**Linear regression** predicts a number by drawing the straight line that best fits the data: $\\hat{y} = wx + b$. \"Best\" means the line with the smallest total **squared error**, where the error (the **residual**) is the vertical gap between a point and the line.",
            "why": [
                "It is the simplest useful model, and the base of many others (logistic regression, neural network layers).",
                "Its slope is easy to explain: \"each extra hour adds 6 marks\".",
                "It trains instantly and gives a strong baseline to beat.",
            ],
            "how": [
                "Start with any line (for example slope 0).",
                "For every point, measure the residual: actual minus predicted.",
                "Square the residuals and average them: the **mean squared error (MSE)**.",
                "Move the slope and intercept to lower the MSE, with gradient descent or with the exact least-squares formula.",
                "Predict a new $y$ by reading the line at the new $x$.",
            ],
            "visual": "ml-linear-regression",
            "notice": "**Try this:** press play and watch the line rotate into place while the MSE curve falls. The red segments are the residuals; switch on *show squared errors* to see each one drawn as a square. Drag a point far away: one outlier makes a big square and pulls the whole line. Raise the *learning rate* to see overshooting.",
            "io": ("One number x per example (and its known y for training)", "A slope w, an intercept b, and a predicted y for any x"),
            "formula": "\\hat{y} = wx + b, \\qquad \\text{MSE} = \\frac{1}{n}\\sum_{i=1}^{n}(y_i - \\hat{y}_i)^2, \\qquad w = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sum (x_i-\\bar x)^2}",
            "symbols": [("w", "slope: change in y when x grows by 1"), ("b", "intercept: prediction when x = 0"), ("\\bar x, \\bar y", "averages of x and y"), ("y_i - \\hat y_i", "the residual of point i")],
            "when": [
                "The relationship looks roughly like a straight line.",
                "You need a fast, explainable baseline for a number.",
                "Not for curved patterns (use polynomial features or trees) or for categories (use logistic regression).",
            ],
            "example": "A cab company fits fare = w × distance + b on past rides and finds about ₹14 per km plus a base fare of about ₹46. The app shows that estimate before every ride.",
            "pros": ["Very fast, exact solution", "Easy to explain each coefficient", "Little risk of overfitting with few features"],
            "cons": ["Only straight-line patterns", "Sensitive to outliers (squares make big errors huge)", "Assumes features add up independently"],
            "mistakes": [
                "Extrapolating far outside the range of the training x values.",
                "Ignoring outliers that drag the line.",
                "Reading the slope as cause and effect; it only shows association.",
            ],
            "code": '''import numpy as np
rng = np.random.default_rng(0)
km = rng.uniform(1, 20, 50)
fare = 50 + 14 * km + rng.normal(0, 15, 50)

# Least squares by hand
w = ((km - km.mean()) * (fare - fare.mean())).sum() / ((km - km.mean()) ** 2).sum()
b = fare.mean() - w * km.mean()
print(f"by hand:      fare = {w:.2f} * km + {b:.2f}")

# %%
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
model = LinearRegression().fit(km.reshape(-1, 1), fare)
print(f"scikit-learn: fare = {model.coef_[0]:.2f} * km + {model.intercept_:.2f}")
pred = model.predict(km.reshape(-1, 1))
print("MSE:", round(mean_squared_error(fare, pred), 1), " R^2:", round(r2_score(fare, pred), 3))
print("predicted fare for 12 km:", round(model.predict([[12]])[0], 1))

# %%
# One outlier pulls the line
km2, fare2 = np.append(km, 19), np.append(fare, 40)
m2 = LinearRegression().fit(km2.reshape(-1, 1), fare2)
print(f"with one outlier: slope {m2.coef_[0]:.2f} (was {model.coef_[0]:.2f})")''',
            "questions": [
                ("Why do we square the errors instead of adding them?", "Positive and negative errors would cancel out. Squaring makes every error positive, punishes big errors more, and gives a smooth loss with an exact solution."),
                ("What does R² mean?", "The share of the variation in y that the model explains. 1 is perfect, 0 is no better than always predicting the average."),
                ("How do outliers affect linear regression?", "Because errors are squared, a single far-away point can pull the line strongly. Robust losses (such as Huber) or removing bad data help."),
            ],
            "mcq": [
                ("In ŷ = wx + b, w is...", ["the intercept", "the slope", "the error", "the prediction"], 1, "w says how much ŷ changes when x grows by 1."),
                ("Linear regression chooses the line that minimises...", ["the number of points above it", "the sum of squared vertical errors", "the slope", "the largest x"], 1, "That is the least-squares criterion."),
                ("R² = 0 means the model...", ["is perfect", "is no better than predicting the mean", "is overfitting", "has no intercept"], 1, "It explains none of the variation."),
            ],
        },
        {
            "slug": "02_Multiple_and_Polynomial_Regression",
            "title": "Multiple and Polynomial Regression",
            "line": "many features at once, and curves made from powers of x",
            "time": 15,
            "meaning": "**Multiple linear regression** uses several features at once: $\\hat y = w_1x_1 + w_2x_2 + \\dots + b$. Each weight says how much the prediction changes when that one feature grows by 1 and the others stay fixed.\n\n**Polynomial regression** fits curves with the same machinery: it adds new features $x^2, x^3, \\dots$ and then fits an ordinary linear model on them. The model is still \"linear\" in its weights, even though the curve bends.",
            "why": [
                "Real outcomes depend on many factors at once.",
                "Many patterns are curved (speed vs fuel use, age vs income).",
                "Shows a key trick: change the features, keep the simple model.",
            ],
            "how": [
                "Put all features in a table $X$ (one column per feature).",
                "For curves, add columns $x^2, x^3, \\dots, x^d$; $d$ is the **degree**.",
                "Solve least squares for one weight per column.",
                "Pick the degree with validation data: too low underfits, too high overfits.",
            ],
            "visual": "ml-poly-regression",
            "notice": "**Try this:** change the *degree*. The boxes show each power-of-x feature with its learned weight as a bar. Degree 1 is a straight line; degree 3 follows the bend; degree 9 starts to wiggle and the test R² drops while the train R² keeps rising.",
            "io": ("Several features per example (or one x expanded into powers)", "One weight per feature, and a predicted number"),
            "formula": "\\hat y = b + \\sum_{j=1}^{d} w_j x_j, \\qquad \\text{polynomial: } \\hat y = b + w_1 x + w_2 x^2 + \\dots + w_d x^d, \\qquad \\mathbf{w} = (X^\\top X)^{-1}X^\\top y",
            "symbols": [("x_j", "feature j"), ("w_j", "weight of feature j"), ("d", "number of features, or the polynomial degree"), ("X", "the feature table with a column of ones for b")],
            "when": [
                "Several numeric features that each push the outcome up or down.",
                "A smooth curve with one or two bends (use a low degree, 2 or 3).",
                "Avoid high degrees: they explode outside the data range.",
            ],
            "example": "Predicting a diabetes disease score from ten health measurements at once (BMI, blood pressure, blood tests) explains about a third of the variation on test data, more than twice as much as BMI alone.",
            "pros": ["Uses many features together", "Polynomials model curves with no new algorithm", "Still fast and exact"],
            "cons": ["High degrees overfit and blow up at the edges", "Correlated features make weights unstable", "Feature scales affect how weights look"],
            "mistakes": [
                "Comparing raw weights of features with different units (scale first).",
                "Using degree 10 because training R² is higher.",
                "Forgetting that $x$ and $x^2$ are strongly correlated; scale the features.",
            ],
            "code": '''from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)

one = LinearRegression().fit(X_tr[["bmi"]], y_tr)
allf = LinearRegression().fit(X_tr, y_tr)
print("test R^2, BMI only:    ", round(r2_score(y_te, one.predict(X_te[["bmi"]])), 3))
print("test R^2, all features:", round(r2_score(y_te, allf.predict(X_te)), 3))
print("weights:", dict(zip(X.columns, allf.coef_.round(0).tolist())))

# %%
# Polynomial regression = linear regression on x, x^2, x^3 ...
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
rng = np.random.default_rng(4)
x = rng.uniform(-1, 1, 60).reshape(-1, 1)
yc = 2 * x.ravel() ** 3 - x.ravel() + rng.normal(0, 0.15, 60)
x_tr, x_te, yc_tr, yc_te = train_test_split(x, yc, test_size=0.5, random_state=0)
for d in [1, 2, 3, 6, 12]:
    m = make_pipeline(PolynomialFeatures(d, include_bias=False), StandardScaler(), LinearRegression()).fit(x_tr, yc_tr)
    print(f"degree {d:2d}  train R^2 {r2_score(yc_tr, m.predict(x_tr)):.3f}  test R^2 {r2_score(yc_te, m.predict(x_te)):.3f}")''',
            "questions": [
                ("Why is polynomial regression still called a linear model?", "The prediction is a weighted sum of features; only the features ($x^2, x^3$) are non-linear in x. The weights enter linearly, so the same least-squares solution works."),
                ("What is multicollinearity and why does it matter?", "Two or more features are strongly correlated. The model cannot tell their effects apart, so weights become unstable and hard to interpret, though predictions may still be fine."),
                ("How do you choose the polynomial degree?", "Try several degrees and keep the one with the best validation or cross-validation score."),
            ],
            "mcq": [
                ("A degree-3 polynomial in one variable uses the features...", ["x only", "x, x², x³", "x³ only", "e^x"], 1, "It adds powers of x up to 3."),
                ("High-degree polynomials usually...", ["underfit", "overfit and swing wildly at the edges", "have no weights", "cannot be trained"], 1, "They follow noise and explode outside the data."),
                ("In multiple regression, the weight of a feature tells you...", ["its correlation with every other feature", "the change in ŷ when that feature grows by 1, others fixed", "the R²", "the number of rows"], 1, "Each weight is a partial effect."),
            ],
        },
        {
            "slug": "03_Logistic_Regression",
            "title": "Logistic Regression",
            "line": "a linear score squashed into a probability for yes/no questions",
            "time": 16,
            "meaning": "**Logistic regression** is a classifier. It computes a linear score $z = w \\cdot x + b$, then passes it through the **sigmoid** function, which squashes any number into a probability between 0 and 1. If the probability is above a **threshold** (usually 0.5), it predicts \"yes\".",
            "why": [
                "It gives probabilities, not just yes/no, so you can rank cases and pick thresholds.",
                "It is fast, stable and explainable: each weight raises or lowers the odds.",
                "It is the standard baseline for any binary classification problem.",
            ],
            "how": [
                "Compute the score $z = w \\cdot x + b$ (a straight-line formula).",
                "Turn it into a probability $p = \\sigma(z) = 1/(1+e^{-z})$.",
                "Compare with the threshold: $p \\ge 0.5$ means class 1.",
                "Training adjusts $w, b$ to minimise **log loss**, which punishes confident wrong answers.",
                "The boundary where $p = 0.5$ is a straight line ($z = 0$).",
            ],
            "visual": "ml-logistic-regression",
            "notice": "**Try this:** hover anywhere to see its score z and probability p. The background colour is the probability. Move the *decision threshold*: the boundary line shifts but the probabilities stay the same. Increase *class overlap* and the probabilities near the middle become less certain.",
            "io": ("Features of one example", "Probability of class 1, and a yes/no decision"),
            "formula": "p = \\sigma(w \\cdot x + b) = \\frac{1}{1 + e^{-(w\\cdot x+b)}}, \\qquad \\text{LogLoss} = -\\frac{1}{n}\\sum \\big[y\\log p + (1-y)\\log(1-p)\\big]",
            "symbols": [("z = w\\cdot x+b", "the linear score (log-odds)"), ("\\sigma", "the sigmoid squashing function"), ("p", "predicted probability of class 1"), ("y", "true class, 0 or 1")],
            "when": [
                "Binary classification where a straight boundary is good enough.",
                "You need calibrated probabilities or explainable weights (medicine, credit).",
                "For more classes, use the softmax version (multinomial logistic regression).",
            ],
            "example": "On the breast cancer dataset, logistic regression on 30 scaled measurements gets about 99% test accuracy and gives each biopsy a probability, so doctors can review borderline cases first.",
            "pros": ["Outputs probabilities", "Fast and explainable", "Works well with many features when regularised"],
            "cons": ["Only straight decision boundaries (without feature engineering)", "Needs scaled features for good training", "Struggles when classes are perfectly separable without regularisation"],
            "mistakes": [
                "Calling it a regression model: it is used for classification.",
                "Always using threshold 0.5 even when missing a positive is much worse than a false alarm.",
                "Forgetting to scale features, which slows or breaks training.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, log_loss

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y   # 1 = malignant
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)

p = model.predict_proba(X_te)[:, 1]
print("first five probabilities of malignant:", p[:5].round(3))
print("test accuracy:", round(accuracy_score(y_te, p >= 0.5), 3), " log loss:", round(log_loss(y_te, p), 3))

# %%
# The sigmoid by hand matches predict_proba
lr = model[-1]; z = model[0].transform(X_te[:3]) @ lr.coef_[0] + lr.intercept_[0]
print("z:", z.round(2), " sigmoid(z):", (1 / (1 + np.exp(-z))).round(3))

# %%
# Lower threshold = catch more cancers, at the cost of more false alarms
for t in [0.5, 0.3, 0.1]:
    pred = (p >= t).astype(int)
    print(f"threshold {t}: recall {recall_score(y_te, pred):.3f}  false alarms {((pred == 1) & (y_te == 0)).sum()}")''',
            "questions": [
                ("Why use the sigmoid?", "It maps any score to a number between 0 and 1 that can be read as a probability, and it is smooth, so the model can be trained with gradients."),
                ("Why log loss and not squared error?", "Log loss heavily punishes confident wrong answers and gives a convex loss for logistic regression, so training finds the global best weights."),
                ("Is the decision boundary of logistic regression linear?", "Yes: p = 0.5 exactly where w·x + b = 0, which is a straight line (or flat plane). Curved boundaries need extra features."),
            ],
            "mcq": [
                ("The sigmoid of 0 is...", ["0", "0.5", "1", "e"], 1, "1/(1+e⁰) = 1/2."),
                ("Lowering the threshold from 0.5 to 0.2 usually...", ["raises recall", "lowers recall", "changes the weights", "changes the probabilities"], 0, "More cases are called positive, so fewer positives are missed."),
                ("Logistic regression is mainly used for...", ["predicting prices", "binary classification", "clustering", "dimensionality reduction"], 1, "Despite its name, it classifies."),
            ],
        },
        {
            "slug": "04_K_Nearest_Neighbours",
            "title": "K-Nearest Neighbours (k-NN)",
            "line": "classify a point by asking its k closest examples",
            "time": 13,
            "meaning": "**k-Nearest Neighbours** has no training step. To classify a new point, it finds the **k** training examples closest to it and lets them **vote**: the most common class wins. For regression it averages their values.\n\n*Analogy:* to guess if a new restaurant is good, ask the 5 people who live closest to it.",
            "why": [
                "Simple to understand and needs no training.",
                "Can draw any boundary shape, however curved.",
                "A good baseline and a useful way to think about similarity.",
            ],
            "how": [
                "Store all training examples.",
                "For a new point, compute its distance to every stored example (usually straight-line, Euclidean).",
                "Take the k nearest ones.",
                "Classification: majority vote. Regression: average.",
            ],
            "visual": "ml-knn",
            "notice": "**Try this:** drag the black query point. The circle reaches its k nearest neighbours and the bar shows their vote. Set *k* to 1: the decision map becomes patchy and follows single noisy points (overfitting). Set it large: the map becomes smooth and may miss detail (underfitting).",
            "io": ("A new point's features plus the stored training set", "The majority class (or average value) of its k nearest neighbours"),
            "formula": "d(a, b) = \\sqrt{\\sum_{j=1}^{d}(a_j - b_j)^2}, \\qquad \\hat y = \\text{most common } y \\text{ among the } k \\text{ nearest}",
            "symbols": [("d(a,b)", "Euclidean distance between two points"), ("k", "number of neighbours that vote (a hyperparameter)")],
            "when": [
                "Small to medium datasets with few features.",
                "Irregular class boundaries.",
                "Avoid with many features (distances become meaningless) or with millions of rows (slow prediction).",
            ],
            "example": "Wine classification: with scaled chemistry measurements, a new wine is assigned the cultivar of the 5 most similar wines in the cellar's records.",
            "pros": ["No training time", "Any boundary shape", "Easy to explain with examples"],
            "cons": ["Slow predictions on big data", "Needs feature scaling", "Weak with many features (curse of dimensionality)"],
            "mistakes": [
                "Not scaling features: a feature measured in thousands drowns out one measured in decimals.",
                "Using an even k for two classes, which allows ties.",
                "Choosing k by training accuracy (k = 1 always scores 100% there).",
            ],
            "code": '''from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

raw = KNeighborsClassifier(5).fit(X_tr, y_tr)
scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(X_tr, y_tr)
print("test accuracy without scaling:", round(raw.score(X_te, y_te), 3))
print("test accuracy with scaling:   ", round(scaled.score(X_te, y_te), 3))

# %%
# Choosing k with cross-validation
for k in [1, 3, 5, 9, 15, 31]:
    cv = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k)), X_tr, y_tr, cv=5)
    print(f"k = {k:2d}  cross-validated accuracy {cv.mean():.3f}")

# %%
# Which neighbours voted for the first test wine?
dist, idx = scaled[-1].kneighbors(scaled[0].transform(X_te[:1]))
print("neighbour classes:", y_tr[idx[0]], " prediction:", scaled.predict(X_te[:1])[0], " true:", y_te[0])''',
            "questions": [
                ("Why must you scale features for k-NN?", "Distance adds up differences across features. A feature with a large range (like income) dominates one with a small range (like age in decades) unless both are put on the same scale."),
                ("What does k control?", "Small k follows local detail and noise (low bias, high variance). Large k averages over many points and gives smooth boundaries (high bias, low variance)."),
                ("Why is k-NN called a lazy learner?", "It does no work at training time; it just stores the data and does all the computation when a prediction is requested."),
            ],
            "mcq": [
                ("k-NN with k = 1 on its own training data gets accuracy...", ["about 50%", "100% (each point is its own neighbour)", "0%", "it cannot be computed"], 1, "That is why training accuracy is useless for choosing k."),
                ("Which step is essential before k-NN?", ["one-hot encoding the label", "feature scaling", "removing all outliers", "adding polynomial features"], 1, "Distances are only fair when features share a scale."),
                ("k-NN is slow at...", ["training", "prediction", "both equally", "neither"], 1, "It compares each new point with all stored examples."),
            ],
        },
        {
            "slug": "05_Naive_Bayes",
            "title": "Naive Bayes",
            "line": "Bayes' theorem with the simplifying assumption that features are independent",
            "time": 15,
            "meaning": "**Naive Bayes** classifies by asking: *given what I see, which class is most likely?* It starts with the **prior** (how common each class is), then multiplies by the **likelihood** of each feature under that class. It is \"naive\" because it assumes the features are independent of each other once you know the class, so it can multiply their likelihoods one by one.",
            "why": [
                "Trains in one pass by counting: extremely fast, even on millions of documents.",
                "Works well for text (word counts) and as a strong baseline.",
                "Shows clearly how evidence updates a belief.",
            ],
            "how": [
                "**Prior:** estimate $P(\\text{class})$ from how often each class appears.",
                "**Likelihoods:** for each class and feature, estimate $P(\\text{feature} \\mid \\text{class})$ (counts for words, a bell curve for numbers).",
                "For a new example, multiply the prior by each feature's likelihood.",
                "**Normalise** so the class scores add up to 1, and pick the biggest.",
            ],
            "visual": "ml-naive-bayes",
            "notice": "**Try this:** the two bell curves are the likelihoods of *links* and *% CAPITALS* for spam and normal mail. Move the *new email* sliders and watch prior × likelihood × likelihood become the final bars. Raise *P(spam) before reading*: the same evidence now tips more easily to spam.",
            "io": ("Feature values (word counts, measurements)", "Probability of each class, and the most likely class"),
            "formula": "P(c \\mid x_1,\\dots,x_d) \\propto P(c)\\prod_{j=1}^{d} P(x_j \\mid c)",
            "symbols": [("P(c)", "prior: how common class c is"), ("P(x_j \\mid c)", "likelihood of feature j's value in class c"), ("\\propto", "\"proportional to\": divide by the total to get probabilities")],
            "when": [
                "Text classification: spam filtering, topic and sentiment tagging.",
                "Very large data or a need for instant training.",
                "Less suitable when features are strongly dependent and exact probabilities matter.",
            ],
            "example": "A spam filter counts how often words like \"free\" and \"winner\" appear in spam vs normal mail. A new email with both words gets a high spam probability even if neither word alone is decisive.",
            "pros": ["Very fast training and prediction", "Works with little data", "Handles thousands of features (words)"],
            "cons": ["Independence assumption is rarely true", "Probabilities are often over-confident", "A word never seen in a class gives zero probability without smoothing"],
            "mistakes": [
                "Forgetting smoothing (Laplace, alpha = 1), so one unseen word zeroes out a class.",
                "Trusting its probabilities as calibrated; the ranking is usually better than the numbers.",
                "Using Gaussian NB on counts, or Multinomial NB on negative numbers.",
            ],
            "code": '''from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB, GaussianNB

texts = ["win a free prize now", "free money winner", "claim your free reward",
         "meeting at noon tomorrow", "project report attached", "lunch with the team today",
         "winner claim prize", "notes from the meeting"]
labels = [1, 1, 1, 0, 0, 0, 1, 0]          # 1 = spam
vec = CountVectorizer()
X = vec.fit_transform(texts)
nb = MultinomialNB(alpha=1.0).fit(X, labels)
for t in ["free prize meeting", "team report tomorrow"]:
    p = nb.predict_proba(vec.transform([t]))[0]
    print(f"{t!r:26} P(spam) = {p[1]:.3f}")

# %%
# Peek inside: which words push towards spam?
import numpy as np
ratio = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
order = np.argsort(ratio)
words = vec.get_feature_names_out()
print("most spammy:", list(words[order[-4:]]), "\\nmost normal:", list(words[order[:4]]))

# %%
# Gaussian Naive Bayes on numeric features
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
Xw, yw = load_wine(return_X_y=True)
print("Gaussian NB on wine, 5-fold accuracy:", cross_val_score(GaussianNB(), Xw, yw, cv=5).mean().round(3))''',
            "questions": [
                ("Why is it called naive?", "It assumes all features are independent given the class, which is almost never exactly true. It works surprisingly well anyway, especially for ranking."),
                ("What is Laplace smoothing?", "Adding a small count (usually 1) to every word in every class, so a word never seen in training does not make a class's probability exactly zero."),
                ("Which Naive Bayes variant would you use for word counts, and for real-valued measurements?", "Multinomial NB for counts; Gaussian NB for continuous measurements; Bernoulli NB for yes/no features."),
            ],
            "mcq": [
                ("The prior P(spam) is...", ["the probability of a word given spam", "how common spam is before looking at the email", "the final answer", "always 0.5"], 1, "It is the starting belief."),
                ("Naive Bayes assumes features are...", ["normally distributed", "independent given the class", "scaled", "binary"], 1, "That allows multiplying the likelihoods."),
                ("Without smoothing, one unseen word can...", ["double the probability", "make a class probability zero", "change the prior", "nothing"], 1, "A zero likelihood multiplies everything to zero."),
            ],
        },
        {
            "slug": "06_Support_Vector_Machines",
            "title": "Support Vector Machines (SVM)",
            "line": "the widest street between two classes, and kernels for curved boundaries",
            "time": 17,
            "meaning": "A **support vector machine** separates two classes with the line that leaves the **widest margin**, like the widest street you can draw between two groups of houses. Only the points on the edge of the street, the **support vectors**, decide where it goes. The **C** setting trades a wide street against points that end up on the street or the wrong side. **Kernels** let SVMs draw curved boundaries.",
            "why": [
                "A wide margin tends to generalise well to new data.",
                "The boundary depends on only a few points, so far-away points do not disturb it.",
                "Kernels handle curved boundaries without building features by hand.",
            ],
            "how": [
                "Look for a line $w \\cdot x + b = 0$ with all points at least a margin away from it.",
                "Maximise the margin width $2/\\lVert w\\rVert$.",
                "Allow some points inside the street, each paying a penalty scaled by **C**.",
                "The points on or inside the margin are the support vectors; the rest do not matter.",
                "For curves, replace dot products with a **kernel** (such as RBF), which compares points in a richer space.",
            ],
            "visual": "ml-svm",
            "notice": "**Try this:** move *C*. Small C gives a wide street with many ringed support vectors (points allowed inside). Large C narrows the street to avoid violations. Click on the plot to add an orange point: only a point near the street moves the boundary.",
            "io": ("Feature vectors with two class labels", "A boundary, the margin, the support vectors, and a class for new points"),
            "formula": "\\min_{w,b}\\ \\tfrac12\\lVert w\\rVert^2 + C\\sum_i \\max\\big(0,\\ 1 - y_i(w\\cdot x_i + b)\\big), \\qquad y_i \\in \\{-1,+1\\}",
            "symbols": [("w, b", "the boundary's direction and offset"), ("2/\\lVert w\\rVert", "the street (margin) width"), ("C", "penalty for points inside the street or misclassified"), ("\\max(0, 1-y\\,z)", "hinge loss: zero for points safely outside the street")],
            "when": [
                "Small to medium datasets with many features (text, gene data).",
                "Clear margins between classes.",
                "Avoid for hundreds of thousands of rows with an RBF kernel (slow); scale features first.",
            ],
            "example": "On the two-moons toy data, a linear SVM gets about 91% test accuracy because the classes curve around each other; an RBF-kernel SVM gets about 94%.",
            "pros": ["Strong with many features and little data", "Robust to far-away points", "Kernels give flexible boundaries"],
            "cons": ["Slow on very large datasets", "No probabilities by default", "C and kernel settings need tuning; features must be scaled"],
            "mistakes": [
                "Not scaling features.",
                "Using a huge C, which overfits by chasing every point.",
                "Using the RBF kernel without tuning gamma.",
            ],
            "code": '''from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = make_moons(400, noise=0.2, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

for C in [0.01, 1, 100]:
    m = make_pipeline(StandardScaler(), SVC(kernel="linear", C=C)).fit(X_tr, y_tr)
    print(f"linear SVM, C={C:<5} test accuracy {m.score(X_te, y_te):.3f}  support vectors {m[-1].n_support_.sum()}")

# %%
for gamma in [0.1, 1, 30]:
    m = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1, gamma=gamma)).fit(X_tr, y_tr)
    print(f"RBF SVM, gamma={gamma:<4} train {m.score(X_tr, y_tr):.3f}  test {m.score(X_te, y_te):.3f}")''',
            "questions": [
                ("What are support vectors?", "The training points on or inside the margin. They alone determine the boundary; removing any other point changes nothing."),
                ("What does C control?", "The trade-off between a wide margin and few violations. Small C allows more violations and a wider, simpler margin; large C fits the training data tightly and can overfit."),
                ("What is the kernel trick?", "Replacing dot products with a kernel function that equals a dot product in a higher-dimensional feature space, so the SVM finds curved boundaries without building those features explicitly."),
            ],
            "mcq": [
                ("An SVM chooses the boundary that...", ["passes through the most points", "has the widest margin", "minimises the number of features", "is vertical"], 1, "Maximum margin is the core idea."),
                ("Increasing C usually makes the margin...", ["wider", "narrower", "unchanged", "disappear"], 1, "Violations cost more, so the street shrinks to avoid them."),
                ("Which kernel gives curved boundaries?", ["linear", "RBF", "none", "identity"], 1, "The RBF kernel compares points by distance and bends the boundary."),
            ],
        },
        {
            "slug": "07_Decision_Trees",
            "title": "Decision Trees",
            "line": "a flowchart of yes/no questions learned from data",
            "time": 16,
            "meaning": "A **decision tree** predicts by asking a series of yes/no questions about the features, such as \"is petal length < 2.45 cm?\", following the answers down the branches until it reaches a **leaf** that gives the prediction. The tree learns which question to ask at each step by choosing the split that makes the groups **purest**.",
            "why": [
                "Easy to read and explain: you can follow the path of any prediction.",
                "Handles numbers and categories, needs no scaling, and captures interactions.",
                "It is the building block of random forests and gradient boosting.",
            ],
            "how": [
                "Start with all examples at the root.",
                "Try every feature and cut-off; measure how mixed the two resulting groups are (**Gini impurity**).",
                "Keep the split that reduces impurity the most.",
                "Repeat inside each branch until a stopping rule (max depth, minimum samples).",
                "A leaf predicts its majority class (or average value for regression).",
            ],
            "visual": "ml-decision-tree",
            "notice": "**Try this:** play to watch splits appear one by one: each split cuts the plot into rectangles and adds a node to the tree. Hover over the plot to highlight the path a point takes. Raise *max depth* and the rectangles become smaller and fit noise.",
            "io": ("Features of an example", "The leaf it lands in: a class (or a number) and the path of questions"),
            "formula": "\\text{Gini}(S) = 1 - \\sum_{c} p_c^2, \\qquad \\text{gain} = \\text{Gini}(S) - \\tfrac{|S_L|}{|S|}\\text{Gini}(S_L) - \\tfrac{|S_R|}{|S|}\\text{Gini}(S_R)",
            "symbols": [("p_c", "share of class c in the group"), ("S_L, S_R", "the left and right groups after a split"), ("\\text{Gini} = 0", "a perfectly pure group")],
            "when": [
                "You need a model a person can read and audit.",
                "Mixed feature types and non-linear interactions.",
                "On its own a deep tree overfits; use limits, or move to a forest or boosting for accuracy.",
            ],
            "example": "On the iris flowers, a depth-2 tree asks about petal width, then petal length, and classifies about 96% of test flowers correctly, with rules a botanist can read.",
            "pros": ["Readable rules", "No scaling needed", "Captures non-linear patterns and interactions"],
            "cons": ["Deep trees overfit badly", "Unstable: small data changes can change the whole tree", "Boundaries are boxy (axis-aligned)"],
            "mistakes": [
                "Growing the tree with no depth limit and trusting its 100% training accuracy.",
                "Reading feature importance from one unstable tree as the truth.",
                "Expecting smooth predictions for regression; trees give steps.",
            ],
            "code": '''from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

iris = load_iris()
X_tr, X_te, y_tr, y_te = train_test_split(iris.data, iris.target, test_size=0.3, stratify=iris.target, random_state=1)
tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X_tr, y_tr)
print(export_text(tree, feature_names=list(iris.feature_names)))
print("test accuracy:", round(tree.score(X_te, y_te), 3))

# %%
# Gini impurity by hand for the root
import numpy as np
p = np.bincount(y_tr) / len(y_tr)
print("root Gini:", round(1 - (p ** 2).sum(), 3))

# %%
# Depth vs accuracy: deep trees memorise
for d in [1, 2, 3, 5, None]:
    t = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X_tr, y_tr)
    print(f"max_depth={str(d):4}  leaves {t.get_n_leaves():2d}  train {t.score(X_tr, y_tr):.3f}  test {t.score(X_te, y_te):.3f}")''',
            "questions": [
                ("How does a tree choose a split?", "It tries every feature and threshold, and keeps the one that most reduces impurity (Gini or entropy) for classification, or variance for regression."),
                ("How do you stop a tree from overfitting?", "Limit max depth, require a minimum number of samples per leaf, prune after growing, or average many trees (random forest)."),
                ("Why don't trees need feature scaling?", "Each split compares one feature to a threshold; changing the units moves the threshold but not which examples go left or right."),
            ],
            "mcq": [
                ("A Gini impurity of 0 means the group is...", ["perfectly mixed", "pure (one class)", "empty", "half and half"], 1, "Only one class is present."),
                ("Which change reduces overfitting in a tree?", ["deeper trees", "a smaller min_samples_leaf", "a lower max_depth", "removing the test set"], 2, "Shallower trees are simpler."),
                ("A tree's decision boundaries in 2-D are made of...", ["circles", "axis-aligned rectangles", "diagonal lines only", "smooth curves"], 1, "Each split cuts along one feature."),
            ],
        },
    ],
}
