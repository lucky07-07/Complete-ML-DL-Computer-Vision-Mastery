"""Chapter 12: Real-world applications."""

CHAPTER = {
    "folder": "12_Real_World_Applications",
    "title": "12 - Real-World Applications",
    "intro": "Four complete case studies that put the earlier chapters together: medical screening (classification with unequal costs), predicting disease progression (regression), customer segmentation (clustering) and recommendations (matrix factorisation). Each one starts from the business or medical question, not the algorithm.",
    "background": "Classification and regression (chapter 02), clustering (chapter 04), model evaluation (chapter 06) and regularisation (chapter 08).",
    "lessons": [
        {
            "slug": "01_Breast_Cancer_Screening",
            "title": "Case Study: Breast Cancer Screening",
            "line": "choose the decision threshold from the cost of each kind of mistake",
            "time": 16,
            "meaning": "A screening model looks at measurements of a breast tumour (from a scan of a cell sample) and estimates the **probability that it is malignant**. The model is only half of the system. Someone must decide **above which probability** a patient is sent for further tests: the **threshold**.\n\nThe two mistakes do not cost the same:\n\n- A **missed cancer** (false negative) can cost a life.\n- A **false alarm** (false positive) costs a biopsy and worry.\n\nSo the threshold should not be 0.5 by default. It should minimise the **total cost**, which needs a number from the doctors: *how many false alarms is one missed cancer worth?*",
            "why": [
                "Most real classification problems have unequal costs: fraud, medical tests, safety alarms.",
                "Shows the gap between a good model (high AUC) and a good decision.",
                "Teaches choosing the threshold on validation data, never on the test set.",
            ],
            "how": [
                "Define the positive class (malignant) and the cost of each mistake with the domain experts.",
                "Train a calibrated probabilistic model (logistic regression with scaling).",
                "Get out-of-fold probabilities on the training set with cross-validation.",
                "Choose the threshold that minimises cost on those out-of-fold probabilities.",
                "Report missed cases, false alarms and cost on the untouched test set.",
            ],
            "visual": "ml-app-screening",
            "notice": "**Try this:** each dot is a test patient, placed by the model's probability (orange = malignant). The red curve is the total cost at each threshold. If a missed cancer costs 10 false alarms, the cheapest threshold for these patients is 0.03: 0 missed cancers and 24 false alarms (cost 24), against 4 missed and 4 false alarms at 0.50 (cost 44). Set the cost to 1 and the best threshold moves up to 0.63 (cost 5 vs 8). This picture picks the threshold *on the test patients themselves* to show the idea; the code below does it properly on training data, and the gain is smaller.",
            "io": ("30 measurements of a tumour sample", "A probability of malignancy, and a yes/no referral after applying the chosen threshold"),
            "formula": "\\text{cost}(t) = c_{\\text{miss}} \\cdot FN(t) + c_{\\text{alarm}} \\cdot FP(t), \\qquad t^* = \\arg\\min_t \\text{cost}(t)",
            "symbols": [("t", "the decision threshold"), ("FN(t), FP(t)", "missed cancers and false alarms at that threshold"), ("c_{\\text{miss}}, c_{\\text{alarm}}", "cost of each mistake (only the ratio matters)")],
            "when": [
                "Any yes/no decision where the two mistakes have different consequences.",
                "When the model outputs reasonably calibrated probabilities.",
                "Always together with experts: the cost ratio is a medical or business judgement, not a technical one.",
            ],
            "example": "On the Wisconsin breast cancer data (code below; 569 patients, 30 features), logistic regression reaches a test ROC AUC of 0.992. The threshold is chosen on out-of-fold training predictions. If a miss costs as much as one false alarm, it picks 0.43: 3 missed and 5 false alarms on the 171 test patients (cost 8, the same as at 0.50). If a miss costs 10 or 50 false alarms, it picks 0.15: 3 missed and 13 false alarms, for a cost of 43 instead of 44 (miss = 10) and 163 instead of 204 (miss = 50). One cancer fewer is missed, at the price of 9 more biopsies.",
            "pros": ["Turns a model into a decision that reflects real costs", "Simple and transparent", "Works with any probabilistic classifier"],
            "cons": ["Needs an agreed cost ratio", "Depends on calibration and on the disease rate staying the same", "Small test sets make the numbers noisy"],
            "mistakes": [
                "Choosing the threshold on the test set and then reporting its result as unbiased (the illustration above does this on purpose).",
                "Reporting accuracy alone, which hides the missed cancers.",
                "Forgetting that a model trained in one hospital may be miscalibrated in another.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score

data = load_breast_cancer()
X, y = data.data, 1 - data.target            # 1 = malignant (the class we must not miss)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
print(f"train {len(y_tr)} patients ({y_tr.sum()} malignant), test {len(y_te)} ({y_te.sum()} malignant)")
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
# out-of-fold probabilities on the training set: used to CHOOSE the threshold
p_oof = cross_val_predict(model, X_tr, y_tr, cv=5, method="predict_proba")[:, 1]
model.fit(X_tr, y_tr)
p_te = model.predict_proba(X_te)[:, 1]
print("test ROC AUC:", round(roc_auc_score(y_te, p_te), 3))

# %%
def cost(y, p, thr, miss_cost):
    tn, fp, fn, tp = confusion_matrix(y, p >= thr, labels=[0, 1]).ravel()
    return miss_cost * fn + fp, fn, fp

grid = np.round(np.arange(0.01, 0.99, 0.01), 2)
for miss_cost in [1, 10, 50]:
    best = min(grid, key=lambda t: cost(y_tr, p_oof, t, miss_cost)[0])     # chosen on TRAINING data
    c_best, fn_b, fp_b = cost(y_te, p_te, best, miss_cost)
    c_half, fn_h, fp_h = cost(y_te, p_te, 0.5, miss_cost)
    print(f"a miss costs {miss_cost:2d} false alarms -> threshold {best:.2f}: test missed {fn_b}, false alarms {fp_b}, cost {c_best}"
          f"   |  threshold 0.50: missed {fn_h}, false alarms {fp_h}, cost {c_half}")''',
            "questions": [
                ("Why not always use a threshold of 0.5?", "0.5 minimises errors only when both mistakes cost the same and the probabilities are calibrated. With unequal costs, the best threshold is lower for the costly-to-miss class."),
                ("Why choose the threshold with cross-validation on the training data?", "Choosing it on the test set fits the threshold to those exact patients, so the reported cost is optimistic. Out-of-fold predictions give honest probabilities for every training patient."),
                ("What should you report to doctors?", "Sensitivity (share of cancers caught), the number of false alarms per 100 patients, and how these change with the threshold, not just accuracy or AUC."),
            ],
            "mcq": [
                ("If a missed cancer is far worse than a false alarm, the threshold should be...", ["raised", "lowered", "kept at 0.5", "set to 1"], 1, "Refer more patients to catch more cancers."),
                ("The threshold should be chosen on...", ["the test set", "validation or out-of-fold training predictions", "the cost of the model", "the number of features"], 1, "The test set is for the final report only."),
                ("A model with AUC 0.99...", ["needs no threshold", "still needs a threshold chosen from the costs", "never misses a cancer", "is always calibrated"], 1, "AUC measures ranking, not the decision."),
            ],
        },
        {
            "slug": "02_Diabetes_Progression",
            "title": "Case Study: Predicting Diabetes Progression",
            "line": "a regression project from one feature to a tuned model",
            "time": 15,
            "meaning": "Doctors want to estimate how much a patient's diabetes will **progress over the next year**, from measurements taken today: age, sex, body-mass index (BMI), blood pressure and six blood tests. The answer is a number, so this is **regression**.\n\nThe project follows the standard path:\n\n1. Beat a trivial baseline (always guessing the average).\n2. Start with the simplest model and one feature.\n3. Add features.\n4. Try regularised and non-linear models.\n5. Use cross-validation to compare them honestly.\n6. Report the error in units a doctor understands.",
            "why": [
                "Shows a full regression workflow on real medical data.",
                "Shows that a simple model can beat a complex one on a small dataset.",
                "Teaches reporting errors in real units (MAE) next to R².",
            ],
            "how": [
                "Split the data into training and test sets.",
                "Compute the baseline: always predict the training average.",
                "Fit linear regression on one feature, then on a few, then on all.",
                "Compare ridge and gradient boosting with 5-fold cross-validation on the training set.",
                "Report test R² and mean absolute error for the final choice.",
            ],
            "visual": "ml-app-diabetes",
            "notice": "**Try this:** start with BMI alone: the orange line explains R² = 0.264 of the variation on the test patients, with a mean absolute error of 53.1, against 66.1 for always guessing the average. Add blood pressure and s5 (a blood serum measurement): R² rises to 0.431 and the error falls to 47.3. On the right, each dot is a test patient; dots on the diagonal are perfect predictions, and the pink lines are the errors.",
            "io": ("10 measurements per patient, taken at the start", "A predicted disease-progression score one year later (range about 25 to 346)"),
            "formula": "\\hat{y} = w_0 + w_1\\,\\text{bmi} + w_2\\,\\text{bp} + w_3\\,\\text{s5} + \\dots, \\qquad \\text{MAE} = \\frac{1}{n}\\sum |y_i - \\hat{y}_i|",
            "symbols": [("\\hat{y}", "predicted progression score"), ("w", "learned weights"), ("\\text{MAE}", "mean absolute error, in the same units as the score")],
            "when": [
                "Predicting a quantity (a score, a price, a demand) from a table of features.",
                "Small datasets: start with linear models, which are hard to beat there.",
                "Not for diagnosis by itself: the remaining error is large, so it supports a doctor, not replaces one.",
            ],
            "example": "With a 309/133 train/test split (code below), always guessing the average gives a test MAE of 59.5. Linear regression on BMI alone reaches R² 0.231 (MAE 51.3); with BMI, blood pressure and s5, R² 0.363 (MAE 45.8); with all 10 features, R² 0.393 (MAE 44.6). Ridge regression is about the same (test R² 0.397). Gradient boosting is worse here: cross-validated R² 0.453 against 0.521 for ridge, and test R² 0.295. With only 442 patients, the straight-line model wins. Note the gap between cross-validated R² (0.521) and test R² (0.397): with 133 test patients, scores move a lot from one split to another.",
            "pros": ["Interpretable weights", "Strong baseline on small data", "Errors in real units"],
            "cons": ["Remaining error is large (much of the variation is unexplained)", "Small data makes every score noisy", "Linear models miss interactions unless you add them"],
            "mistakes": [
                "Skipping the baseline, so nobody knows if R² 0.4 is good.",
                "Choosing the model by the test score instead of cross-validation.",
                "Assuming the more complex model is better.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error

data = load_diabetes(as_frame=True)
X, y = data.data, data.target                  # target: disease progression one year after baseline
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
print(f"{len(X_tr)} training patients, {len(X_te)} test patients; target range {y.min():.0f} to {y.max():.0f}")
print(f"always guess the training average: test MAE {mean_absolute_error(y_te, np.full(len(y_te), y_tr.mean())):.1f}")

# %%
for cols in [["bmi"], ["bmi", "bp", "s5"], list(X.columns)]:
    m = LinearRegression().fit(X_tr[cols], y_tr)
    pred = m.predict(X_te[cols])
    name = ", ".join(cols) if len(cols) <= 3 else "all 10 features"
    print(f"linear regression on {name:16s} test R2 {r2_score(y_te, pred):.3f}, MAE {mean_absolute_error(y_te, pred):.1f}")

# %%
for name, m in [("ridge (all features)", RidgeCV(alphas=np.logspace(-3, 2, 30))),
                ("gradient boosting", HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0))]:
    cv = cross_val_score(m, X_tr, y_tr, cv=5, scoring="r2")
    m.fit(X_tr, y_tr); pred = m.predict(X_te)
    print(f"{name:22s} 5-fold CV R2 {cv.mean():.3f} +/- {cv.std():.3f}; test R2 {r2_score(y_te, pred):.3f}, MAE {mean_absolute_error(y_te, pred):.1f}")''',
            "questions": [
                ("Why report MAE as well as R²?", "R² is relative and hard to feel; MAE says how far off a typical prediction is in the score's own units, which a doctor can judge."),
                ("Why can gradient boosting lose to linear regression here?", "With 442 patients and mostly roughly linear effects, the flexible model fits noise; the simple model has less variance."),
                ("Why do cross-validated and test R² differ?", "Both are estimates from limited data. A single test set of 133 patients is noisy; cross-validation averages over 5 splits."),
            ],
            "mcq": [
                ("The first model to compare against is...", ["a deep network", "always predicting the average", "gradient boosting", "k-means"], 1, "A baseline sets the bar."),
                ("Adding BMI, blood pressure and s5 instead of BMI alone...", ["lowered R²", "raised R² and lowered the error", "had no effect", "made the model classify"], 1, "More informative features help."),
                ("To choose between ridge and boosting you should use...", ["the test set", "cross-validation on the training set", "the number of parameters", "the training score"], 1, "The test set stays for the final report."),
            ],
        },
        {
            "slug": "03_Customer_Segmentation",
            "title": "Case Study: Customer Segmentation",
            "line": "group customers by recency, frequency and spend",
            "time": 15,
            "meaning": "A shop wants to treat different customers differently: reward the loyal ones, win back the ones who stopped buying. Nobody has labelled the customers, so this is **clustering**. A classic description of each customer is **RFM**:\n\n- **Recency:** days since the last order.\n- **Frequency:** orders per year.\n- **Monetary value:** money spent per year.\n\nThese numbers are very **skewed** (a few customers spend 50 times more), so they are log-transformed and scaled before k-means. The final step matters most: **describe each segment in plain words** and check that it is useful for the business.",
            "why": [
                "One of the most common uses of clustering in industry (marketing, retention).",
                "Shows the full path: feature design, transformation, choosing K, profiling.",
                "Shows that a clustering score alone does not decide the answer.",
            ],
            "how": [
                "Compute recency, frequency and spend for each customer.",
                "Log-transform the skewed columns and standardise them.",
                "Run k-means for several K and look at the silhouette score.",
                "Profile each segment (median recency, frequency, spend) and give it a name.",
                "Choose K by score *and* usefulness; check that segments are stable.",
            ],
            "visual": "ml-app-segmentation",
            "notice": "**Try this:** customers are plotted by orders per year and (log) spend, and k-means colours them into segments. The bars on the right show each segment's average recency, orders and spend. Change K: the silhouette is 0.549 for K = 2, 0.516 for K = 3, 0.562 for K = 4 (the best here), 0.528 for K = 5 and 0.496 for K = 6.",
            "io": ("For each customer: recency, frequency and spend", "A segment number per customer, and a profile (typical values) for each segment"),
            "formula": "x' = \\frac{\\log(1 + x) - \\mu}{\\sigma}, \\qquad \\min \\sum_{i} \\lVert x'_i - c_{k(i)} \\rVert^2",
            "symbols": [("x", "a raw RFM value"), ("x'", "the log-transformed, standardised value"), ("c_k", "centre of segment k"), ("k(i)", "the segment of customer i")],
            "when": [
                "Marketing, retention and pricing decisions where different groups need different actions.",
                "As exploration before building a predictive model (for example churn).",
                "Not as a substitute for prediction: segments describe the past, they do not forecast who will leave.",
            ],
            "example": "The code below builds 1,000 **synthetic** customers from four hidden behaviours (no real shop data is used): loyal big spenders, regular small baskets, occasional big orders and lapsed customers. After a log transform and scaling, the silhouette is 0.5511 for K = 2 and 0.5508 for K = 4, practically a tie. K = 4 recovers the hidden groups almost perfectly (98.3% of customers sit in their group's segment) and gives four segments with clear actions: median 9 days since last order and 2,983 a year (loyal), 20 days and 457 (regular), 78 days and 695 (occasional), and 276 days and 83 (lapsed). The score alone would not have chosen it.",
            "pros": ["No labels needed", "Simple, explainable segments", "Directly useful for marketing actions"],
            "cons": ["K is a judgement call", "Sensitive to scaling and transformations", "Segments can shift over time"],
            "mistakes": [
                "Clustering raw spend, so a few big customers dominate the distances.",
                "Choosing K by the silhouette score alone.",
                "Never naming or profiling the segments, so nobody can act on them.",
            ],
            "code": '''import numpy as np, pandas as pd
pd.set_option("display.width", 140); pd.set_option("display.max_columns", 20)
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# SYNTHETIC customers (no real shop data): four kinds of behaviour, mixed together
rng = np.random.default_rng(0)
groups = {  # name: (count, days since last order, orders per year, average order value)
    "loyal big spenders":    (150, 10, 24, 120),
    "regular small baskets": (300, 20, 18, 25),
    "occasional big orders": (200, 90, 4, 150),
    "lapsed":                (350, 300, 2, 30),
}
rows = []
for name, (n, rec, freq, aov) in groups.items():
    rows.append(pd.DataFrame({
        "recency_days": rng.gamma(4, rec / 4, n).round() + 1,
        "orders_per_year": rng.poisson(freq, n) + 1,
        "avg_order_value": rng.lognormal(np.log(aov), 0.3, n).round(2),
        "true_group": name}))
df = pd.concat(rows, ignore_index=True)
df["spend_per_year"] = (df.orders_per_year * df.avg_order_value).round(2)
print(df.drop(columns="true_group").describe().loc[["mean", "50%", "max"]].round(1))

# %%
features = np.log1p(df[["recency_days", "orders_per_year", "spend_per_year"]])   # skewed money/time -> log
Z = StandardScaler().fit_transform(features)
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)
    print(f"K = {k}: silhouette {silhouette_score(Z, km.labels_):.4f}")

# %%
km = KMeans(n_clusters=4, n_init=10, random_state=0).fit(Z)
df["segment"] = km.labels_
profile = df.groupby("segment").agg(customers=("segment", "size"), recency_days=("recency_days", "median"),
                                    orders_per_year=("orders_per_year", "median"), spend_per_year=("spend_per_year", "median"))
print(profile.round(0))
print("\\nhow the segments line up with the hidden true groups:")
ct = pd.crosstab(df.segment, df.true_group)
print(ct)
print(f"customers in the majority true group of their segment: {ct.max(axis=1).sum() / len(df):.1%}")''',
            "questions": [
                ("Why log-transform spend before clustering?", "Spend is heavily skewed; without the log, distances are dominated by the few biggest spenders and most customers end up in one segment."),
                ("How do you choose the number of segments?", "Combine a score (silhouette, elbow) with usefulness: can the business name each segment and act on it differently? Check stability across random seeds or time periods."),
                ("How would you use the segments afterwards?", "Different campaigns per segment, then measure the effect with an A/B test; or use the segment as a feature in a churn model."),
            ],
            "mcq": [
                ("RFM stands for...", ["random forest model", "recency, frequency, monetary value", "rate, factor, mean", "regression, fitting, metrics"], 1, "Three numbers describing buying behaviour."),
                ("Before k-means on RFM data you should usually...", ["one-hot encode everything", "log-transform skewed columns and scale", "remove all big spenders", "add labels"], 1, "Distances must be comparable."),
                ("If two values of K have almost the same silhouette...", ["always take the smaller K", "pick the one whose segments are most useful and stable", "average them", "use K = 1"], 1, "The score does not decide alone."),
            ],
        },
        {
            "slug": "04_Recommender_Systems",
            "title": "Case Study: Recommender Systems",
            "line": "fill in a sparse rating table with matrix factorisation",
            "time": 17,
            "meaning": "A streaming service knows a few ratings from each user and wants to guess the rest, to recommend films each person will probably like. Arrange users as rows and films as columns: the **rating table** is mostly empty (often more than 95%).\n\n**Collaborative filtering** fills it using patterns across users: people who agreed in the past tend to agree again. **Matrix factorisation** gives each user a short vector of hidden tastes and each film a vector of hidden traits (the **factors**, for example *how much action* or *how serious*). The predicted rating is:\n\n- the overall average,\n- plus the user's and the film's bias,\n- plus the dot product of their two vectors.\n\nThe vectors are learned with gradient descent on the known ratings, with **regularisation** to avoid overfitting the few ratings available.",
            "why": [
                "Recommendations drive a large share of what people watch, buy and read online.",
                "Shows how a low-rank model can learn from very sparse data.",
                "Matrix factorisation won the Netflix Prize era and is the base of many modern systems.",
            ],
            "how": [
                "Collect (user, item, rating) triples; hold out some as a test set.",
                "Compute baselines: the overall average and each item's average.",
                "Initialise small random user and item vectors with k factors, plus bias terms.",
                "For each known rating: error = rating − prediction; nudge the biases and both vectors to reduce it, minus a penalty λ on their size.",
                "Choose k and λ by test (or validation) RMSE; recommend the unseen items with the highest predictions.",
            ],
            "visual": "ml-app-recommender",
            "notice": "**Try this:** purple cells are known ratings, orange cells are predictions and red outlines are held-out test ratings (12 synthetic users, 10 films). With 2 factors and λ = 0.12, the test error (RMSE) ends at 0.494, against 0.805 for predicting each film's average. With 1 factor and λ = 0.1 the model is too simple (0.880). With 5 factors and no regularisation, it memorises the training ratings and the test error rises to 0.891.",
            "io": ("A sparse table of known ratings (user, item, rating)", "A predicted rating for every user-item pair, and the top unseen items for each user"),
            "formula": "\\hat{r}_{ui} = \\mu + b_u + b_i + p_u \\cdot q_i, \\qquad \\min \\sum_{(u,i)\\,\\text{known}} (r_{ui} - \\hat{r}_{ui})^2 + \\lambda\\,(\\lVert p_u \\rVert^2 + \\lVert q_i \\rVert^2 + b_u^2 + b_i^2)",
            "symbols": [("\\mu", "overall average rating"), ("b_u, b_i", "user and item bias (a generous user, a popular film)"), ("p_u, q_i", "the user's taste vector and the item's trait vector (k numbers each)"), ("\\lambda", "regularisation strength")],
            "when": [
                "Many users and items, with explicit ratings or implicit signals (clicks, watch time).",
                "Enough interactions per user and per item to learn their vectors.",
                "New users or items with no history (cold start) need extra information, such as item descriptions or popularity.",
            ],
            "example": "The code below builds a **synthetic** table of 200 users and 100 films. The ratings come from 2 hidden taste factors plus noise, and about 10% of the cells (2,056 ratings) are known; 411 of them are held out for testing.\n\n- Predicting the overall average gives a test RMSE of 1.133, and each film's average 1.091.\n- Matrix factorisation with 2 factors and λ = 0.05 reaches 0.804.\n- With 1 factor it reaches only 1.092.\n- With 10 factors and no regularisation, the training error falls to 0.146 but the test error rises to 1.097 (overfitting); adding λ = 0.1 brings it back to 0.949.\n\nFor user 0, the five top recommendations have predicted ratings from 4.63 down to 4.19, and their true hidden ratings are 5, 4, 4, 3 and 4. That user's average true rating is 3.16.",
            "pros": ["Learns from sparse data", "Factors often have meaning (genres, tone)", "Fast to train and to predict"],
            "cons": ["Cold start for new users and items", "Needs tuning of k and λ", "Popular items can dominate; diversity needs extra care"],
            "mistakes": [
                "Evaluating on ratings that were used for training.",
                "Too many factors without regularisation (overfitting the few ratings).",
                "Optimising only rating error, when the real goal is the quality of the top few recommendations.",
            ],
            "code": '''import numpy as np

# SYNTHETIC ratings: 200 users x 100 films, each with 2 hidden "taste" numbers; users rated ~10% of films
rng = np.random.default_rng(0)
U, M, TRUE_K = 200, 100, 2
user_taste, film_trait = rng.normal(size=(U, TRUE_K)), rng.normal(size=(M, TRUE_K))
film_quality = rng.normal(0, 0.5, M)
full = np.clip(np.round(3.2 + film_quality + 0.8 * user_taste @ film_trait.T + rng.normal(0, 0.5, (U, M))), 1, 5)
rated = rng.random((U, M)) < 0.10
users, films = np.nonzero(rated)
ratings = full[users, films]
idx = rng.permutation(len(ratings)); n_test = len(idx) // 5
test, train = idx[:n_test], idx[n_test:]
print(f"{len(ratings)} ratings ({rated.mean():.0%} of the table); train {len(train)}, test {len(test)}")
rmse = lambda pred, ids: np.sqrt(np.mean((pred - ratings[ids]) ** 2))
mu = ratings[train].mean()
film_avg = np.array([ratings[train][films[train] == m].mean() if (films[train] == m).any() else mu for m in range(M)])
print(f"baseline: overall average      test RMSE {rmse(np.full(len(test), mu), test):.3f}")
print(f"baseline: each film's average  test RMSE {rmse(film_avg[films[test]], test):.3f}")

# %%
def factorise(k, lam, epochs=60, lr=0.02, seed=0):
    r = np.random.default_rng(seed)
    P, Q = r.normal(0, 0.1, (U, k)), r.normal(0, 0.1, (M, k))      # user tastes, film traits
    bu, bm = np.zeros(U), np.zeros(M)                               # user and film biases
    for _ in range(epochs):
        for i in r.permutation(train):
            u, m = users[i], films[i]
            e = ratings[i] - (mu + bu[u] + bm[m] + P[u] @ Q[m])
            bu[u] += lr * (e - lam * bu[u]); bm[m] += lr * (e - lam * bm[m])
            P[u], Q[m] = P[u] + lr * (e * Q[m] - lam * P[u]), Q[m] + lr * (e * P[u] - lam * Q[m])
    return lambda u, m: mu + bu[u] + bm[m] + np.sum(P[u] * Q[m], axis=-1)

for k, lam in [(1, 0.05), (2, 0.05), (2, 0.0), (10, 0.0), (10, 0.1)]:
    predict = factorise(k, lam)
    print(f"factors {k:2d}, lambda {lam:.2f}: train RMSE {rmse(predict(users[train], films[train]), train):.3f}, "
          f"test RMSE {rmse(predict(users[test], films[test]), test):.3f}")

# %%
predict = factorise(2, 0.05)
u = 0
unseen = np.where(~rated[u])[0]
scores = predict(np.full(len(unseen), u), unseen)
top = unseen[np.argsort(-scores)[:5]]
print(f"user {u}: top 5 recommended films {top.tolist()}")
print(f"  predicted ratings {np.round(np.sort(scores)[::-1][:5], 2).tolist()}")
print(f"  true (hidden) ratings {full[u, top].tolist()}; user's average true rating over all films {full[u].mean():.2f}")''',
            "questions": [
                ("What is the cold-start problem?", "A new user or item has no ratings, so it has no learned vector. Systems fall back on popularity, ask a few questions, or use content features (genre, description)."),
                ("Why add user and item biases?", "Some users rate everything high and some films are liked by everyone; the biases capture this, so the factors can focus on taste."),
                ("How would you evaluate a recommender beyond RMSE?", "Ranking metrics on held-out interactions (precision@k, recall@k, NDCG), coverage and diversity, and ultimately an online A/B test."),
            ],
            "mcq": [
                ("Collaborative filtering uses...", ["only item descriptions", "patterns in the ratings of many users", "the user's age", "a fixed list of bestsellers"], 1, "Similar users help each other."),
                ("In matrix factorisation, a predicted rating is mainly...", ["the sum of all ratings", "a dot product of user and item vectors (plus biases)", "a random number", "the item's price"], 1, "Plus the overall average and biases."),
                ("Many factors and no regularisation tends to...", ["underfit", "overfit the known ratings", "fix cold start", "reduce training error to the baseline"], 1, "Training error falls, test error rises."),
            ],
        },
    ],
}
