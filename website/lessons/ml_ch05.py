"""Chapter 05: Feature engineering."""

CHAPTER = {
    "folder": "05_Feature_Engineering",
    "title": "05 - Feature Engineering",
    "intro": "Turning raw columns into inputs a model can use well: scaling, encoding categories, filling in missing values, choosing features and creating new ones. Good features often beat a fancier model.",
    "lessons": [
        {
            "slug": "01_Feature_Scaling",
            "title": "Feature Scaling",
            "line": "put every feature on a similar range so no single unit dominates",
            "time": 12,
            "meaning": "**Feature scaling** changes the range of each numeric feature so they are comparable. Income in rupees (lakhs) and age in years live on very different scales; a model that measures distance would treat a ₹1,000 difference as far bigger than a 30-year age gap.\n\n*Analogy:* comparing a race time in seconds with a height in kilometres. Before you add them up, you convert both to a common scale.",
            "why": [
                "Distance-based models (k-NN, k-means, SVM with an RBF kernel) depend on it completely.",
                "Gradient descent converges much faster when features have similar ranges.",
                "Regularisation (ridge, lasso) penalises all weights equally, which is only fair if features are on the same scale.",
            ],
            "how": [
                "**Min-max scaling:** x' = (x − min) ÷ (max − min), which maps to 0..1.",
                "**Standardisation:** x' = (x − mean) ÷ standard deviation, giving mean 0 and spread 1.",
                "**Robust scaling:** x' = (x − median) ÷ IQR, which ignores extreme values.",
                "Learn min, max, mean or median from the **training set only**, then apply the same numbers to validation and test data.",
            ],
            "visual": "ml-scaling",
            "notice": "**Try this:** the left panel is drawn to scale: age is squashed into a thin line, so the 5 nearest neighbours of the purple person are just people with similar incomes. After scaling (right), age counts too and k-NN accuracy jumps from about 53% to about 89%. Switch the scaler to *none*, then add the income outlier and compare *min-max* with *robust*.",
            "io": ("Numeric feature columns with different units and ranges", "The same columns on comparable scales (same rows, same order)"),
            "formula": "x'_{\\text{std}} = \\frac{x - \\mu}{\\sigma}, \\qquad x'_{\\text{minmax}} = \\frac{x - x_{\\min}}{x_{\\max} - x_{\\min}}, \\qquad x'_{\\text{robust}} = \\frac{x - \\text{median}}{\\text{IQR}}",
            "symbols": [("\\mu, \\sigma", "mean and standard deviation of the feature in the training set"), ("\\text{IQR}", "interquartile range: the 75th minus the 25th percentile")],
            "when": [
                "Always for k-NN, k-means, SVM, PCA, neural networks and regularised linear models.",
                "Robust scaling when there are outliers.",
                "Not needed for tree-based models (decision trees, random forests, boosting): they only compare a feature with a threshold.",
            ],
            "example": "On the wine dataset (13 chemical measurements with very different ranges), k-NN reaches 72% test accuracy on raw features and 96% after scaling (min-max, standard and robust all give 96% here). A random forest scores 100% with or without scaling.",
            "pros": ["Cheap and simple", "Big gains for distance and gradient-based models", "Makes regularisation fair"],
            "cons": ["Must be fitted on training data only", "Min-max is sensitive to outliers", "Adds a step you must repeat at prediction time"],
            "mistakes": [
                "Fitting the scaler on the whole dataset before splitting: information from the test set leaks in.",
                "Scaling the target or one-hot columns without thinking about it.",
                "Forgetting to apply the same fitted scaler to new data in production.",
            ],
            "code": '''from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

X, y = load_wine(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
print("feature ranges (min..max) of the first 3 columns:")
for j in range(3):
    print(f"  column {j}: {X_tr[:, j].min():7.2f} .. {X_tr[:, j].max():7.2f}")
print("column 12 (proline):", X_tr[:, 12].min(), "..", X_tr[:, 12].max())

# %%
for name, scaler in [("no scaling", None), ("min-max", MinMaxScaler()), ("standard", StandardScaler()), ("robust", RobustScaler())]:
    steps = [scaler] if scaler else []
    model = make_pipeline(*steps, KNeighborsClassifier(n_neighbors=5)).fit(X_tr, y_tr)
    print(f"k-NN with {name:10s}: test accuracy {model.score(X_te, y_te):.3f}")

# %%
rf_raw = RandomForestClassifier(random_state=0).fit(X_tr, y_tr).score(X_te, y_te)
rf_std = make_pipeline(StandardScaler(), RandomForestClassifier(random_state=0)).fit(X_tr, y_tr).score(X_te, y_te)
print(f"random forest: raw {rf_raw:.3f}, standardised {rf_std:.3f}")''',
            "questions": [
                ("Standardisation or min-max scaling?", "Standardisation is the usual default and copes better with outliers; min-max is handy when you need a fixed 0..1 range (for example, image pixels). Robust scaling is best when there are strong outliers."),
                ("Why fit the scaler only on training data?", "The test set must act like unseen future data. Using its mean or max to scale would leak information about it into training."),
                ("Do decision trees need scaling?", "No. A tree splits on thresholds of one feature at a time, and rescaling a feature does not change the order of its values."),
            ],
            "mcq": [
                ("After standardisation, a feature has...", ["range 0..1", "mean 0 and standard deviation 1", "median 0 and IQR 1", "no negative values"], 1, "That is the definition of standardisation."),
                ("Which model is least affected by scaling?", ["k-NN", "SVM", "random forest", "k-means"], 2, "Trees compare one feature with a threshold, so the scale does not matter."),
                ("One huge outlier squashes all other values close to 0 with...", ["min-max scaling", "robust scaling", "no scaling", "one-hot encoding"], 0, "The outlier becomes the max, so everyone else is divided by a huge range."),
            ],
        },
        {
            "slug": "02_Encoding_Categorical_Features",
            "title": "Encoding Categorical Features",
            "line": "turn words like city or colour into numbers without inventing a fake order",
            "time": 13,
            "meaning": "A **categorical** feature takes values from a fixed set of names: city, colour, payment method. Models need numbers, so we **encode** the categories.\n\n- **Label (ordinal) encoding:** each category gets an integer code. Only correct when the categories really have an order (small < medium < large).\n- **One-hot encoding:** one new 0/1 column per category.\n- **Target encoding:** replace each category with the average target value for that category, computed on training data and smoothed towards the overall average.",
            "why": [
                "Almost every real dataset has text categories.",
                "A wrong encoding silently makes a model worse: label codes suggest Delhi (3) is \"more\" than Bhopal (1).",
                "With thousands of categories (product IDs, postcodes), one-hot explodes and target encoding keeps it to one column.",
            ],
            "how": [
                "Check whether the categories have a real order. If yes, use ordinal codes in that order.",
                "If not, and there are few categories, use one-hot (drop one column for linear models to avoid redundancy).",
                "For many categories, use target encoding with smoothing, computed inside cross-validation folds to avoid leakage.",
                "Decide what happens to a category never seen in training (for example, `handle_unknown=\"ignore\"`).",
            ],
            "visual": "ml-encoding",
            "notice": "**Try this:** switch the encoding. With label codes, the linear model has to draw one straight line through the cities in alphabetical order (red dashed line) and its error is about 3 times higher. One-hot and target encoding both let it learn each city's own rent.",
            "io": ("A column of category names, such as cities", "One or more numeric columns: a code, a set of 0/1 columns, or an average target value"),
            "formula": "\\text{TE}(c) = \\frac{n_c \\, \\bar{y}_c + m \\, \\bar{y}}{n_c + m}",
            "symbols": [("n_c", "number of training rows with category c"), ("\\bar{y}_c", "average target for category c"), ("\\bar{y}", "overall average target"), ("m", "smoothing strength: how many rows of the overall average to mix in")],
            "when": [
                "**Ordinal codes:** ordered categories (education level, T-shirt size), and for tree models generally.",
                "**One-hot:** unordered categories with up to a few dozen values, especially for linear models and neural networks.",
                "**Target encoding:** high-cardinality columns (hundreds or thousands of values).",
            ],
            "example": "Predicting rent from city: a linear model with label codes has a test error (RMSE) of about 7.4 thousand rupees; with one-hot it drops to about 2.6. In the code below (600 rentals), the cross-validated R² of a linear model is 0.10 with ordinal codes and 0.90 with one-hot or target encoding.",
            "pros": ["One-hot makes no assumptions about order", "Target encoding stays compact with many categories", "Ordinal codes are tiny and work well for trees"],
            "cons": ["One-hot creates many sparse columns", "Target encoding can leak the target if not done inside folds", "Ordinal codes invent an order that may not exist"],
            "mistakes": [
                "Label-encoding unordered categories for a linear model or k-NN.",
                "Computing target encoding on the full data, including the rows being predicted.",
                "Not handling categories that appear only in the test data.",
            ],
            "code": '''import numpy as np
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, KFold
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
cities = np.array(["Agra", "Bhopal", "Chennai", "Delhi", "Indore", "Pune"])
rent = {"Agra": 12, "Bhopal": 9, "Chennai": 22, "Delhi": 28, "Indore": 10, "Pune": 20}
city = rng.choice(cities, size=600)
y = np.array([rent[c] for c in city]) + rng.normal(0, 2.5, size=600)
X = city.reshape(-1, 1)

print("one-hot columns for 'Delhi':", OneHotEncoder().fit(X).transform([["Delhi"]]).toarray()[0])
print("ordinal code for 'Delhi':   ", OrdinalEncoder().fit(X).transform([["Delhi"]])[0])

# %%
for name, enc in [("ordinal codes", OrdinalEncoder()), ("one-hot", OneHotEncoder(handle_unknown="ignore")), ("target encoding", TargetEncoder(cv=KFold(5, shuffle=True, random_state=0)))]:
    r2 = cross_val_score(make_pipeline(enc, LinearRegression()), X, y, cv=5, scoring="r2").mean()
    print(f"{name:16s}: cross-validated R2 = {r2:.3f}")

# %%
te = TargetEncoder(cv=KFold(5, shuffle=True, random_state=0)).fit(X, y)
print("learned target encoding per city:")
for c, v in zip(te.categories_[0], te.encodings_[0]):
    print(f"  {c:8s} {v:6.2f}   (true average {rent[c]})")''',
            "questions": [
                ("Why is label encoding risky for a linear model?", "The model treats the codes as numbers and assumes the effect grows evenly from code 0 to code 5. For unordered categories that order is meaningless."),
                ("What is the dummy-variable trap?", "With an intercept, the one-hot columns of one feature always add up to 1, so one column is redundant. Dropping one column (drop=\"first\") removes the perfect collinearity."),
                ("How do you stop target encoding from leaking?", "Compute each row's encoding from other rows only: inside cross-validation folds (scikit-learn's TargetEncoder does this with cross-fitting) and with smoothing towards the global mean."),
            ],
            "mcq": [
                ("Colour has the values red, green and blue (no order). For logistic regression, use...", ["label encoding", "one-hot encoding", "drop the column", "min-max scaling"], 1, "One-hot treats each colour as its own yes/no feature."),
                ("A postcode column has 20,000 values. A compact choice is...", ["one-hot encoding", "target encoding", "label encoding for a linear model", "dropping all rows"], 1, "It turns the column into a single numeric column."),
                ("Smoothing in target encoding mainly helps...", ["frequent categories", "rare categories", "numeric features", "the test set size"], 1, "A rare category's average is noisy, so it is pulled towards the overall average."),
            ],
        },
        {
            "slug": "03_Missing_Values",
            "title": "Handling Missing Values",
            "line": "fill in blanks sensibly, and let the model know they were blank",
            "time": 13,
            "meaning": "Real data has **missing values**: a sensor fails, a customer skips a question. Most models cannot accept blanks, so we either drop rows or columns, or **impute** (fill in) the missing values.\n\n- **Mean or median imputation:** fill with the column's average or middle value.\n- **Most-frequent:** for categories.\n- **k-NN imputation:** copy the average from the most similar complete rows.\n- **Model-based (iterative) imputation:** predict the missing feature from the other features.\n\nOften it also helps to add a **missing indicator**: a 0/1 column saying \"this value was blank\".",
            "why": [
                "Dropping every row with a blank can throw away most of the data.",
                "Being missing can itself be informative (an empty \"income\" field may mean something).",
                "Some imputations distort the data, which hurts the model and any statistics you report.",
            ],
            "how": [
                "Find out *why* values are missing: at random, or for a reason related to the data.",
                "Start with a simple imputer (median for numbers, most-frequent for categories) plus missing indicators.",
                "Try k-NN or iterative imputation when features are strongly related.",
                "Fit the imputer on the training data only, inside a pipeline.",
                "Tree boosters like HistGradientBoosting and XGBoost can handle blanks natively.",
            ],
            "visual": "ml-imputation",
            "notice": "**Try this:** with *mean* imputation every missing value lands on the same horizontal line, the spread of feature 2 shrinks and its correlation with feature 1 drops from 0.95 to 0.80. Switch to *regression*: the error falls from about 0.23 to about 0.08 and the correlation is kept. Raise the missing share to 50% and compare again.",
            "io": ("A table with some blank cells", "The same table with every blank filled (optionally plus 0/1 missing-indicator columns)"),
            "formula": "\\hat{x}_{ij} = \\begin{cases} x_{ij} & \\text{if observed} \\\\ \\text{mean}_j \\text{ or } \\text{median}_j \\text{ or } f_j(x_{i,-j}) & \\text{if missing} \\end{cases}",
            "symbols": [("x_{ij}", "value of feature j for row i"), ("f_j(x_{i,-j})", "a model that predicts feature j from the row's other features")],
            "when": [
                "**Median:** quick, robust default for numbers.",
                "**k-NN or iterative:** when features are correlated and you have enough rows.",
                "**Drop the column:** when most of it is missing and it is not important.",
                "**Native handling:** gradient-boosted trees learn which way to send blanks.",
            ],
            "example": "On the diabetes dataset with 30% of the blood-pressure, BMI and blood-sugar values removed at random, the code below compares imputers inside a pipeline. With no blanks the model scores R² 0.480. Iterative imputation gets closest (0.458); mean and k-NN imputation give about 0.43 to 0.44. Dropping incomplete rows keeps only 158 of 442 patients: the score (0.448) looks fine, but it is measured on a much smaller, possibly different group of people.",
            "pros": ["Keeps all rows", "Simple imputers are fast and robust", "Model-based imputers keep relationships between features"],
            "cons": ["Mean imputation shrinks variance and weakens correlations", "Model-based imputation is slower and can overfit", "Every imputation invents values, so uncertainty is understated"],
            "mistakes": [
                "Imputing before splitting, so the test rows influence the fill values.",
                "Dropping all incomplete rows without checking how many are lost.",
                "Forgetting that \"missing\" may carry information: add an indicator column.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

X, y = load_diabetes(return_X_y=True)
rng = np.random.default_rng(0)
X_miss = X.copy()
for j in [2, 3, 8]:                       # bmi, blood pressure, blood sugar (s5)
    X_miss[rng.random(len(X)) < 0.3, j] = np.nan
print("rows with at least one blank:", np.isnan(X_miss).any(axis=1).sum(), "of", len(X))

# %%
print(f"no blanks at all (reference): R2 = {cross_val_score(Ridge(alpha=0.1), X, y, cv=5).mean():.3f}")
keep = ~np.isnan(X_miss).any(axis=1)
print(f"drop incomplete rows ({keep.sum()} left): R2 = {cross_val_score(Ridge(alpha=0.1), X_miss[keep], y[keep], cv=5).mean():.3f}")
for name, imp in [("mean", SimpleImputer(strategy="mean")), ("median + indicator", SimpleImputer(strategy="median", add_indicator=True)),
                  ("k-NN (k=5)", KNNImputer(n_neighbors=5)), ("iterative", IterativeImputer(random_state=0))]:
    r2 = cross_val_score(make_pipeline(imp, Ridge(alpha=0.1)), X_miss, y, cv=5).mean()
    print(f"{name:20s}: R2 = {r2:.3f}")''',
            "questions": [
                ("Why add a missing-indicator column?", "If the fact that a value is missing is related to the target, the indicator lets the model use that signal, even after the blank has been filled."),
                ("Mean or median imputation?", "The median is not pulled by outliers or skewed distributions, so it is usually the safer default for numeric features."),
                ("What does mean imputation do to the data?", "It puts all missing values at one point, which reduces the feature's variance and weakens its correlation with other features."),
            ],
            "mcq": [
                ("The safest place to fit an imputer is...", ["on the whole dataset", "on the training data, inside a pipeline", "on the test set", "after the model is trained"], 1, "That keeps test data unseen."),
                ("Which imputer uses other features to guess a missing value?", ["mean", "most frequent", "iterative (model-based)", "constant"], 2, "It predicts each feature from the others."),
                ("Mean imputation tends to...", ["increase variance", "reduce variance", "add outliers", "remove rows"], 1, "Every filled value sits exactly at the mean."),
            ],
        },
        {
            "slug": "04_Feature_Selection",
            "title": "Feature Selection",
            "line": "keep the features that help and drop the ones that only add noise",
            "time": 14,
            "meaning": "**Feature selection** chooses a subset of the input features. Fewer, better features give simpler, faster models that overfit less and are easier to explain.\n\nThree families:\n\n- **Filter methods** score each feature on its own (correlation, mutual information, an ANOVA F-test) and keep the top ones.\n- **Wrapper methods** try subsets with a real model: **forward selection** adds features one at a time, **backward elimination** removes them, **RFE** repeatedly drops the weakest.\n- **Embedded methods** select while training: lasso sets weights to exactly zero; tree models give importances.",
            "why": [
                "Irrelevant features add noise and give the model more ways to overfit.",
                "Fewer features mean faster training and cheaper data collection.",
                "A short list of features is easier to explain to people.",
            ],
            "how": [
                "Remove obvious junk first: constant columns, IDs, exact duplicates.",
                "Use a quick filter to rank features.",
                "Use forward selection, RFE or lasso to pick a subset judged by **validation** performance.",
                "Do the selection inside cross-validation, never on the whole dataset.",
            ],
            "visual": "ml-feature-selection",
            "notice": "**Try this:** the filter bars rank *f3* (a noisy copy of f0) as the second-best feature, but forward selection adds it only 6th because once f0 is in, f3 adds almost nothing. Training R² keeps rising with every extra feature, while validation R² peaks at 5 features and then slowly falls.",
            "io": ("A table with many candidate features and the target", "A smaller list of chosen features (and a model trained on them)"),
            "formula": "S_{k+1} = S_k \\cup \\{\\arg\\max_{j \\notin S_k} \\; \\text{score}_{\\text{val}}(S_k \\cup \\{j\\})\\}",
            "symbols": [("S_k", "the set of features chosen after k steps"), ("\\text{score}_{\\text{val}}", "validation score of a model trained on those features")],
            "when": [
                "Many features compared with rows (genes, text, sensor channels).",
                "When you need a small, explainable model.",
                "When collecting each feature costs money or time.",
            ],
            "example": "The breast-cancer dataset has 30 features. With all 30, a scaled logistic regression reaches 97.9% cross-validated accuracy. A filter (ANOVA F-test) keeping only the best 5 still reaches 94.7%, and 10 features give 96.0%. Recursive feature elimination keeps 26 features and scores about the same as all 30 (98.2%): here most features carry some signal.",
            "pros": ["Less overfitting", "Faster, cheaper, simpler models", "Easier to explain"],
            "cons": ["Wrapper methods are slow (many models to train)", "Filters miss interactions and redundancy", "Selection itself can overfit if done outside cross-validation"],
            "mistakes": [
                "Selecting features on the full dataset and then cross-validating: a classic leak (see the Data Leakage lesson).",
                "Dropping correlated features blindly: sometimes both carry useful signal.",
                "Trusting one run: selected subsets can change a lot between folds.",
            ],
            "code": '''from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectKBest, f_classif, RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
print(f"all 30 features:       accuracy {cross_val_score(base, X, y, cv=cv).mean():.3f}")

# %%
for k in [2, 5, 10]:
    pipe = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k), LogisticRegression(max_iter=2000))
    print(f"filter, best {k:2d}:       accuracy {cross_val_score(pipe, X, y, cv=cv).mean():.3f}")

# %%
rfe = RFECV(LogisticRegression(max_iter=2000), cv=cv, min_features_to_select=1)
rfe.fit(StandardScaler().fit_transform(X), y)
print("RFECV keeps", rfe.n_features_, "features; its best CV accuracy:", round(rfe.cv_results_["mean_test_score"].max(), 3))''',
            "questions": [
                ("Filter or wrapper method?", "Filters are fast and model-free but judge each feature alone. Wrappers test subsets with the real model, so they catch redundancy and interactions, at a much higher cost."),
                ("How does lasso perform feature selection?", "Its L1 penalty pushes some weights to exactly zero, which removes those features from the model."),
                ("Why must selection happen inside cross-validation?", "If the selection sees the validation rows, it picks features that happen to fit them, and the score becomes optimistic."),
            ],
            "mcq": [
                ("Forward selection starts with...", ["all features", "no features", "a random half", "only the target"], 1, "It adds the most useful feature at each step."),
                ("A filter method scores features...", ["one at a time", "in all subsets", "with the test set", "by training a deep network"], 0, "That is what makes it fast, and blind to redundancy."),
                ("Training score keeps rising as features are added because...", ["the data changes", "more features always allow a closer fit to the training rows", "of scaling", "of the learning rate"], 1, "Validation score is the one to watch."),
            ],
        },
        {
            "slug": "05_Feature_Creation",
            "title": "Feature Creation",
            "line": "build new columns that make the pattern easy for the model to see",
            "time": 13,
            "meaning": "**Feature creation** (feature engineering in the narrow sense) builds new input columns from the existing ones using what you know about the problem:\n\n- **Ratios and differences:** price per square metre, debt-to-income.\n- **Polynomials and interactions:** x², x·y.\n- **Dates:** day of week, month, \"is a holiday\", hours since last purchase.\n- **Aggregates:** a customer's average spend over the last 30 days.\n- **Binning and logs:** turning skewed money amounts into log(amount).\n\nA simple model with the right feature often beats a complex model without it.",
            "why": [
                "Models can only use the information they are given, in the form they are given it.",
                "A linear model cannot draw a circle, but it can if you give it x² + y².",
                "Domain knowledge is often the biggest source of accuracy gains.",
            ],
            "how": [
                "Ask what would help a human expert decide, and compute that.",
                "Add the feature, retrain, and compare the **validation** score.",
                "Keep features that help; drop ones that do not.",
                "Compute every created feature the same way for training, validation and new data (use a pipeline or function).",
            ],
            "visual": "ml-feature-creation",
            "notice": "**Try this:** with raw x and y, logistic regression can only cut the square with a straight line (about 70% test accuracy). Add the new column r² = x² + y²: in the new view on the right, the classes separate along r², and a straight cut there is a circle in the original picture (about 92%).",
            "io": ("Existing columns (numbers, dates, IDs, text)", "Extra columns that express useful patterns directly"),
            "formula": "\\phi(x, y) = (x,\\; y,\\; x^2 + y^2) \\;\\Rightarrow\\; w_0 + w_1 x + w_2 y + w_3 (x^2 + y^2) = 0 \\text{ is a circle}",
            "symbols": [("\\phi", "the feature map: old inputs → new inputs"), ("w", "weights of the linear model")],
            "when": [
                "Linear and distance-based models that cannot build interactions on their own.",
                "Time series and transaction data (lags, rolling averages, time since last event).",
                "Whenever domain knowledge suggests a meaningful quantity.",
            ],
            "example": "Predicting California house prices, the code below adds bedrooms per room and the logs of population, occupancy and income. A linear model's cross-validated R² rises from 0.604 to 0.662. On XOR-style data, adding the single product feature x·y lifts logistic regression from 53% (chance) to 97%.",
            "pros": ["Often the largest accuracy gain", "Makes simple models powerful and explainable", "Encodes expert knowledge"],
            "cons": ["Needs domain knowledge and time", "Too many created features can overfit", "Features using future information cause leakage"],
            "mistakes": [
                "Creating a feature from information not available at prediction time (for example, \"total purchases this month\" when predicting on day 3).",
                "Computing aggregates over the whole dataset, including test rows.",
                "Adding hundreds of polynomial features without regularisation.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import cross_val_score, KFold

data = fetch_california_housing(as_frame=True)
df, y = data.frame.drop(columns="MedHouseVal"), data.target
cv = KFold(5, shuffle=True, random_state=0)
print(f"raw 8 features:       R2 = {cross_val_score(LinearRegression(), df, y, cv=cv).mean():.3f}")

# %%
new = df.copy()
new["bedrooms_per_room"] = df["AveBedrms"] / df["AveRooms"]
new["log_population"] = np.log1p(df["Population"])
new["log_occupancy"] = np.log(df["AveOccup"])
new["log_income"] = np.log(df["MedInc"])
print(f"with 4 created ones: R2 = {cross_val_score(LinearRegression(), new, y, cv=cv).mean():.3f}")

# %%
# XOR: the class depends on the product x*y, which a straight line cannot use
rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, size=(600, 2))
cls = (X[:, 0] * X[:, 1] > 0).astype(int)
plain = cross_val_score(LogisticRegression(), X, cls, cv=5).mean()
with_xy = cross_val_score(LogisticRegression(), np.c_[X, X[:, 0] * X[:, 1]], cls, cv=5).mean()
print(f"XOR data: plain {plain:.3f}, with the x*y feature {with_xy:.3f}")''',
            "questions": [
                ("Why can a created feature beat a bigger model?", "It hands the model the pattern directly. A linear model with the right feature can be as accurate as a complex model and stays simple and explainable."),
                ("Give two useful features from a timestamp.", "Day of week and hour of day (for weekly and daily patterns), plus flags like weekend or public holiday, and time since the previous event."),
                ("What is target leakage in feature creation?", "Building a feature from information that would not be known at prediction time, or that is derived from the target itself. It inflates validation scores and fails in production."),
            ],
            "mcq": [
                ("A logistic regression gets XOR data right after adding...", ["x + y", "the product x·y", "a constant column", "the row number"], 1, "The class depends exactly on the sign of x·y."),
                ("Price per square metre is an example of...", ["a ratio feature", "one-hot encoding", "imputation", "scaling"], 0, "It divides one column by another."),
                ("Which feature leaks the future when predicting a loan default at application time?", ["applicant's income", "number of missed payments in the next year", "age", "loan amount"], 1, "It is only known after the outcome happens."),
            ],
        },
    ],
}
