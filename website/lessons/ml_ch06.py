"""Chapter 06: Model evaluation."""

CHAPTER = {
    "folder": "06_Model_Evaluation",
    "title": "06 - Model Evaluation",
    "intro": "How to tell whether a model is actually good: the confusion matrix, precision, recall and F1, multi-class averages, ROC and precision-recall curves, log loss, cross-validation, data leakage and class imbalance.",
    "lessons": [
        {
            "slug": "01_Confusion_Matrix_Precision_Recall",
            "title": "Confusion Matrix, Precision, Recall and F1",
            "line": "count the four kinds of right and wrong answers, then combine them",
            "time": 15,
            "meaning": "For a yes/no classifier, every prediction falls into one of four boxes, the **confusion matrix**:\n\n- **TP** (true positive): really yes, predicted yes.\n- **FN** (false negative): really yes, predicted no (a miss).\n- **FP** (false positive): really no, predicted yes (a false alarm).\n- **TN** (true negative): really no, predicted no.\n\nFrom these we get **precision** (of everything flagged, how much was right), **recall** (of everything real, how much we caught) and **F1** (one number that balances both).\n\n*Analogy:* a fishing net. Recall: how many of the fish in the lake you caught. Precision: how much of what is in your net is fish rather than old boots.",
            "why": [
                "Accuracy hides which mistakes a model makes, and some mistakes cost far more than others.",
                "A missed cancer (FN) and a false alarm (FP) have very different consequences.",
                "Precision and recall let you tune the decision threshold for the real cost of each mistake.",
            ],
            "how": [
                "The model outputs a score or probability for each example.",
                "Choose a **threshold**: score ≥ threshold means \"predict positive\".",
                "Count TP, FN, FP and TN against the true labels.",
                "Compute precision = TP ÷ (TP + FP), recall = TP ÷ (TP + FN), F1 = 2PR ÷ (P + R).",
                "Move the threshold to trade precision against recall.",
            ],
            "visual": "ml-confusion",
            "notice": "**Try this:** drag the threshold. Lower it to 0.2: recall climbs towards 100% but precision falls, because healthy people get flagged too. Raise it to 0.8: precision rises and recall drops. Then lower *share of positives*: accuracy stays high while precision suffers, because there are so few sick people to find.",
            "io": ("True labels and the model's scores (plus a threshold)", "A 2 × 2 table of counts, and precision, recall, F1, accuracy"),
            "formula": "\\text{precision} = \\frac{TP}{TP + FP}, \\quad \\text{recall} = \\frac{TP}{TP + FN}, \\quad F_1 = \\frac{2 \\cdot \\text{precision} \\cdot \\text{recall}}{\\text{precision} + \\text{recall}}",
            "symbols": [("TP, FP, FN, TN", "true positives, false positives, false negatives, true negatives"), ("F_1", "harmonic mean of precision and recall: high only when both are high")],
            "when": [
                "**Recall** first when misses are costly: disease screening, fraud, safety faults.",
                "**Precision** first when false alarms are costly: spam filters, recommending a risky treatment.",
                "**F1** when you need one number and both matter, especially with imbalanced classes.",
            ],
            "example": "On the breast-cancer dataset (malignant = positive), the logistic regression below catches 60 of 64 malignant tumours at the default 0.5 threshold (recall 93.8%) with 4 false alarms (precision 93.8%). Lowering the threshold to 0.1 catches 63 of 64 (recall 98.4%), but precision falls to 81.8%. Raising it to 0.8 gives no false alarms at all (precision 100%) and misses 7 tumours.",
            "pros": ["Shows exactly which mistakes happen", "Precision and recall map to real costs", "Works for any threshold"],
            "cons": ["Depends on the threshold you pick", "F1 ignores true negatives", "Precision depends on how common the positive class is"],
            "mistakes": [
                "Reporting accuracy alone on imbalanced data.",
                "Mixing up which class is \"positive\" (scikit-learn uses label 1 by default).",
                "Choosing the threshold on the test set instead of the validation set.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, classification_report

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y                                  # make malignant = 1 (the positive class)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
p = model.predict_proba(X_te)[:, 1]

pred = (p >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
print(f"threshold 0.5:  TP {tp}  FN {fn}  FP {fp}  TN {tn}")
print(classification_report(y_te, pred, target_names=["benign", "malignant"], digits=3))

# %%
for t in [0.1, 0.2, 0.5, 0.8, 0.95]:
    pred = (p >= t).astype(int)
    print(f"threshold {t:4.2f}: precision {precision_score(y_te, pred):.3f}  recall {recall_score(y_te, pred):.3f}  F1 {f1_score(y_te, pred):.3f}")''',
            "questions": [
                ("Explain precision and recall to a non-technical manager.", "Precision: when the model raises an alarm, how often is it right? Recall: of all the real cases, how many did the model raise an alarm for?"),
                ("Why is F1 a harmonic mean instead of a plain average?", "The harmonic mean is dragged down by the smaller value, so a model cannot score well by being excellent at one and terrible at the other."),
                ("How would you choose the threshold for a cancer screening model?", "Decide the minimum acceptable recall (for example 99%) on the validation set, then choose the highest threshold that still achieves it, to keep false alarms as low as possible."),
            ],
            "mcq": [
                ("A model flags 50 emails as spam; 40 are really spam. Its precision is...", ["40%", "80%", "50%", "can't tell"], 1, "Precision = 40 ÷ 50."),
                ("There are 100 fraud cases and the model catches 70. Its recall is...", ["70%", "30%", "100%", "can't tell"], 0, "Recall = 70 ÷ 100."),
                ("Lowering the threshold usually...", ["raises precision, lowers recall", "raises recall, lowers precision", "changes nothing", "raises both"], 1, "More cases are flagged: more caught, more false alarms."),
            ],
        },
        {
            "slug": "02_Multiclass_Metrics",
            "title": "Multi-class Metrics: Macro, Weighted and Micro F1",
            "line": "score each class, then decide how much each class should count",
            "time": 12,
            "meaning": "With more than two classes, the confusion matrix becomes a k × k table: rows are the true class, columns the prediction. We compute precision, recall and F1 **for each class** (that class versus the rest) and then average:\n\n- **Macro** average: plain mean over classes. Every class counts equally, however rare.\n- **Weighted** average: weighted by how many examples each class has.\n- **Micro** average: pool every decision first. For single-label problems, micro F1 equals accuracy.",
            "why": [
                "Accuracy and weighted F1 can look great while a small class is completely ignored.",
                "Macro F1 reveals poor performance on rare classes.",
                "Choosing the average is choosing what you care about: every example equally, or every class equally.",
            ],
            "how": [
                "Build the k × k confusion matrix.",
                "For each class c: precision = diagonal ÷ column total, recall = diagonal ÷ row total.",
                "Compute each class's F1.",
                "Average them: macro (equal weights), weighted (by class size), or micro (pooled counts).",
            ],
            "visual": "ml-multiclass-f1",
            "notice": "**Try this:** lower the rabbit recall to 0. Accuracy only falls from 86% to 84.5% and weighted F1 stays above 0.82, but macro F1 drops to 0.57, because one of three classes is now completely failed. Raise it to 100% and the three averages come together.",
            "io": ("True classes and predicted classes for many examples", "A k × k confusion matrix, per-class precision/recall/F1, and macro, weighted and micro averages"),
            "formula": "F_1^{\\text{macro}} = \\frac{1}{K}\\sum_{c=1}^{K} F_{1,c}, \\qquad F_1^{\\text{weighted}} = \\sum_{c=1}^{K} \\frac{n_c}{n} F_{1,c}",
            "symbols": [("K", "number of classes"), ("F_{1,c}", "F1 of class c treated as positive"), ("n_c / n", "share of examples that belong to class c")],
            "when": [
                "**Macro F1:** every class matters equally (rare diseases, minority languages).",
                "**Weighted F1:** you care about the typical example but want precision and recall.",
                "**Accuracy / micro:** balanced classes, equal costs.",
            ],
            "example": "On the handwritten digits dataset, a deliberately weak classifier that sees only 4 of the 64 pixels reaches 52.9% accuracy (= micro F1) and a macro F1 of 0.508. The per-class table tells the real story: digit 0 has F1 0.92, while digit 2 has only 0.27 and is confused mostly with 1 and 3.",
            "pros": ["Per-class scores show exactly where the model fails", "Macro F1 protects small classes", "Same ideas work for any number of classes"],
            "cons": ["Several averages can confuse readers", "Macro F1 is noisy when a class has very few examples", "Still depends on the chosen decision rule"],
            "mistakes": [
                "Reporting \"F1\" without saying which average.",
                "Reading weighted F1 as if every class were doing well.",
                "Ignoring the per-class table that classification_report prints.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

X, y = load_digits(return_X_y=True)
X = X[:, [20, 28, 36, 44]]                 # a weak model: only 4 of the 64 pixels
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
pred = LogisticRegression(max_iter=2000).fit(X_tr, y_tr).predict(X_te)

print("accuracy   ", round(accuracy_score(y_te, pred), 3))
print("micro F1   ", round(f1_score(y_te, pred, average="micro"), 3))
print("weighted F1", round(f1_score(y_te, pred, average="weighted"), 3))
print("macro F1   ", round(f1_score(y_te, pred, average="macro"), 3))

# %%
per = f1_score(y_te, pred, average=None)
print("F1 per digit:", np.round(per, 2))
print("worst digit:", per.argmin(), " best digit:", per.argmax())
print("row of the confusion matrix for the worst digit:", confusion_matrix(y_te, pred)[per.argmin()])''',
            "questions": [
                ("When does macro F1 differ a lot from weighted F1?", "When the classes are imbalanced and the model performs differently on small and large classes. A small class done badly hurts macro F1 much more."),
                ("Why does micro F1 equal accuracy for single-label problems?", "Pooling all classes, every wrong prediction is exactly one false positive (for the predicted class) and one false negative (for the true class), so micro precision = micro recall = accuracy."),
                ("Which average would you report for a rare-disease classifier?", "Macro F1 (and the per-class recall), because the rare classes are the ones that matter."),
            ],
            "mcq": [
                ("Macro F1 gives each class...", ["weight equal to its size", "equal weight", "zero weight if rare", "weight equal to its precision"], 1, "That is why rare classes affect it strongly."),
                ("In a k × k confusion matrix, the correct predictions are on...", ["the first row", "the diagonal", "the last column", "the corners"], 1, "True class = predicted class."),
                ("For single-label classification, micro F1 equals...", ["macro F1", "accuracy", "recall of the largest class", "AUC"], 1, "Pooled precision and recall both equal accuracy."),
            ],
        },
        {
            "slug": "03_ROC_and_PR_Curves",
            "title": "ROC and Precision-Recall Curves",
            "line": "look at every threshold at once and summarise with an area",
            "time": 15,
            "meaning": "Instead of judging a classifier at one threshold, sweep the threshold from high to low and record what happens:\n\n- The **ROC curve** plots the true-positive rate (recall) against the false-positive rate. **ROC-AUC** is the area under it: the probability that a random positive gets a higher score than a random negative. 0.5 = guessing, 1.0 = perfect.\n- The **precision-recall (PR) curve** plots precision against recall. Its area, **average precision (AP)**, is more informative when positives are rare; its baseline is the share of positives.",
            "why": [
                "They measure how well the model **ranks** examples, independent of any one threshold.",
                "They let you pick a threshold that fits your costs afterwards.",
                "PR curves expose weak models on rare-event problems where ROC looks flattering.",
            ],
            "how": [
                "Sort the examples by score, highest first.",
                "Lower the threshold past one example at a time and update TP and FP counts.",
                "Plot (FPR, TPR) for ROC and (recall, precision) for PR.",
                "Compute the area under each curve.",
            ],
            "visual": "ml-roc-pr",
            "notice": "**Try this:** press play to sweep the threshold and watch both curves being traced. Then set *share of positives* to 5%: ROC-AUC barely changes (about 0.93) but PR-AUC falls from about 0.77 to about 0.59, because precision suffers when positives are rare. Set *separation* to 0 and ROC-AUC drops to about 0.5.",
            "io": ("True labels and model scores", "A ROC curve and a PR curve, with their areas (ROC-AUC, AP)"),
            "formula": "\\text{TPR} = \\frac{TP}{TP + FN}, \\quad \\text{FPR} = \\frac{FP}{FP + TN}, \\quad \\text{AUC} = P(\\text{score}(x^+) > \\text{score}(x^-))",
            "symbols": [("\\text{TPR}", "true-positive rate = recall"), ("\\text{FPR}", "false-positive rate: share of negatives wrongly flagged"), ("x^+, x^-", "a random positive and a random negative example")],
            "when": [
                "**ROC-AUC:** comparing rankers when both classes matter and are not extremely imbalanced.",
                "**PR-AUC / AP:** rare positives (fraud, disease, search results).",
                "Use the curve itself to pick an operating threshold.",
            ],
            "example": "On a synthetic fraud-like problem with 2.5% positives (code below), logistic regression has an ROC-AUC of 0.75, which sounds respectable, but its average precision is only 0.076. To catch 80% of the positives it must flag 55% of the negatives. Random scores get ROC-AUC 0.54 and AP 0.03 (about the positive rate).",
            "pros": ["Threshold-free summary", "ROC-AUC has a clear ranking meaning", "PR curves are honest on rare events"],
            "cons": ["A single area hides where on the curve the model is good", "ROC can look optimistic with heavy imbalance", "Neither measures calibration (are the probabilities right?)"],
            "mistakes": [
                "Comparing PR-AUC values across datasets with different positive rates.",
                "Computing AUC from hard 0/1 predictions instead of scores.",
                "Thinking a high AUC means the probabilities are well calibrated.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

X, y = make_classification(n_samples=20000, n_features=10, n_informative=4, weights=[0.98], flip_y=0.01, class_sep=0.8, random_state=1)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
print("share of positives in test:", round(y_te.mean(), 4))

score = LogisticRegression(max_iter=1000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
print(f"logistic regression: ROC-AUC {roc_auc_score(y_te, score):.3f}   average precision {average_precision_score(y_te, score):.3f}")
rand = np.random.default_rng(0).random(len(y_te))
print(f"random scores:       ROC-AUC {roc_auc_score(y_te, rand):.3f}   average precision {average_precision_score(y_te, rand):.3f}")

# %%
fpr, tpr, thr = roc_curve(y_te, score)
i = np.argmax(tpr >= 0.8)
print(f"to catch 80% of positives: threshold {thr[i]:.3f}, false-positive rate {fpr[i]:.3f}")''',
            "questions": [
                ("What does an ROC-AUC of 0.8 mean?", "If you pick one random positive and one random negative, the model gives the positive the higher score 80% of the time."),
                ("When prefer the PR curve over ROC?", "When positives are rare and you care about the quality of the flagged cases. False positives matter there, and the PR curve reflects them directly through precision."),
                ("Can a model have high ROC-AUC but poor precision?", "Yes. With very few positives, even a small false-positive rate means many false alarms compared with true positives."),
            ],
            "mcq": [
                ("A model that scores at random has ROC-AUC of about...", ["0", "0.5", "1", "the positive rate"], 1, "Its ROC curve is the diagonal."),
                ("The baseline of a PR curve is...", ["0.5", "the share of positives", "1", "the AUC"], 1, "A random model's precision equals the positive rate."),
                ("ROC curves plot TPR against...", ["precision", "FPR", "accuracy", "threshold"], 1, "False-positive rate on the x-axis."),
            ],
        },
        {
            "slug": "04_Log_Loss",
            "title": "Log Loss (Cross-Entropy)",
            "line": "reward honest probabilities and punish confident mistakes",
            "time": 12,
            "meaning": "**Log loss** (binary or categorical cross-entropy) scores **probabilities**, not just right/wrong answers. For each example, it takes the probability the model gave to the **true** class, p, and charges −log(p). Being sure and right costs almost nothing; being sure and wrong costs a lot. The final score is the average.\n\n*Analogy:* a weather forecaster. Saying \"90% rain\" on a dry day should cost more than saying \"60% rain\" on that day.",
            "why": [
                "It is the loss that logistic regression and neural network classifiers actually minimise.",
                "It checks whether the probabilities can be trusted, which accuracy ignores.",
                "Kaggle competitions and risk models often use it as the official metric.",
            ],
            "how": [
                "For each example, look up the probability given to the true class, p.",
                "Clip p away from 0 (for example to 1e-15) so the log is finite.",
                "Compute −log(p).",
                "Average over all examples.",
            ],
            "visual": "ml-log-loss",
            "notice": "**Try this:** nine predictions are correct; one is wrong. Slide the wrong one's confidence from 0.5 to 0.999. Accuracy stays at 90% the whole time, but the log loss nearly quadruples (0.22 → 0.84), because the cost of that single confident mistake rises from 0.69 to 6.9, more than all nine correct ones combined.",
            "io": ("True labels and predicted probabilities", "One number ≥ 0 (lower is better)"),
            "formula": "\\text{LogLoss} = -\\frac{1}{n}\\sum_{i=1}^{n} \\big[ y_i \\log p_i + (1 - y_i) \\log (1 - p_i) \\big]",
            "symbols": [("y_i", "true label (0 or 1)"), ("p_i", "predicted probability of class 1"), ("n", "number of examples")],
            "when": [
                "When the probabilities themselves are used (risk scores, betting, ranking, cost calculations).",
                "To compare models that will be calibrated or combined.",
                "As the training loss for classifiers.",
            ],
            "example": "In the code below, two models have the same accuracy (83.3%) on the same 6 examples. The careful one has log loss 0.364; the over-confident one has 0.776, more than double, and almost all of it comes from one prediction costing 4.6. Always predicting the base rate 0.5 gives the \"know-nothing\" baseline of 0.693.",
            "pros": ["Uses the full probability, not just the decision", "Smooth, so it is good for training", "Punishes over-confidence"],
            "cons": ["Hard to interpret on its own", "One confident mistake can dominate", "Undefined at p = 0 without clipping"],
            "mistakes": [
                "Passing predicted classes (0/1) instead of probabilities.",
                "Comparing log loss across datasets with different class balances.",
                "Ignoring calibration: a model can rank well yet have poor log loss.",
            ],
            "code": '''import numpy as np
from sklearn.metrics import log_loss, accuracy_score

y = np.array([1, 1, 1, 0, 0, 0])
careful = np.array([0.8, 0.7, 0.4, 0.3, 0.2, 0.1])     # one mistake, made with low confidence
overconfident = np.array([0.99, 0.99, 0.01, 0.01, 0.01, 0.01])  # same mistake, made with 99% confidence
for name, p in [("careful", careful), ("over-confident", overconfident)]:
    print(f"{name:15s}: accuracy {accuracy_score(y, p >= 0.5):.3f}   log loss {log_loss(y, p):.3f}")

# %%
base = np.full(len(y), y.mean())
print(f"always predict the base rate {y.mean():.2f}: log loss {log_loss(y, base):.3f}")
print("cost of each over-confident prediction:", np.round(-np.log(np.where(y == 1, overconfident, 1 - overconfident)), 3))''',
            "questions": [
                ("Why can't you use accuracy as a training loss?", "Accuracy changes in jumps and has zero gradient almost everywhere, so gradient descent cannot use it. Log loss is smooth and gives a useful gradient."),
                ("What log loss does a model get that always predicts 0.5?", "log 2 ≈ 0.693 for every example, so 0.693 overall."),
                ("How do you fix over-confident probabilities?", "Calibrate them on validation data (Platt scaling or isotonic regression), or regularise the model more."),
            ],
            "mcq": [
                ("The true class gets p = 1. The log-loss cost is...", ["0", "1", "infinite", "0.5"], 0, "−log(1) = 0."),
                ("As p for the true class approaches 0, the cost...", ["approaches 0", "approaches 1", "grows without limit", "becomes negative"], 2, "−log(p) → ∞."),
                ("Two models have equal accuracy. The one with lower log loss...", ["has better-calibrated, less over-confident probabilities", "is always faster", "has more features", "has higher recall"], 0, "Log loss rewards honest probabilities."),
            ],
        },
        {
            "slug": "05_Cross_Validation",
            "title": "Cross-Validation",
            "line": "let every part of the data take a turn as the test set",
            "time": 14,
            "meaning": "One train/validation split gives one score, and that score depends on which rows happened to land in validation. **k-fold cross-validation** cuts the data into k equal **folds**, trains k times (each time holding out a different fold), and reports the average and spread of the k scores.\n\n**Stratified** k-fold keeps the class proportions the same in every fold. Other variants: **group** k-fold (keep all rows of one patient together) and **time-series** split (always validate on the future).",
            "why": [
                "A more reliable estimate than a single split, especially on small datasets.",
                "The spread across folds shows how stable the model is.",
                "It is the standard way to compare models and tune hyperparameters.",
            ],
            "how": [
                "Shuffle (unless the order matters) and split into k folds, stratified by class.",
                "For each fold: train on the other k − 1 folds, score on this one.",
                "Report mean ± standard deviation of the k scores.",
                "Keep a separate final test set that cross-validation never touches.",
            ],
            "visual": "ml-cross-validation",
            "notice": "**Try this:** each round frames a different validation fold. With stratified folds every fold holds 4 or 5 orange rows and the scores are steady (87.6% ± 6.8%). Turn *stratified* off: the file is sorted by class, so the first three folds hold no orange rows at all, and the scores swing wildly (± 22.8%).",
            "io": ("A dataset, a model and a number of folds k", "k scores, summarised as mean ± standard deviation"),
            "formula": "\\text{CV score} = \\frac{1}{k}\\sum_{j=1}^{k} \\text{score}\\big(f_{-j},\\; D_j\\big)",
            "symbols": [("D_j", "fold j, used for validation"), ("f_{-j}", "the model trained on all folds except j"), ("k", "number of folds, typically 5 or 10")],
            "when": [
                "Small or medium datasets, where one split is too noisy.",
                "Comparing models or tuning hyperparameters.",
                "**GroupKFold** when rows from the same person or source must not be split; **TimeSeriesSplit** for time-ordered data.",
            ],
            "example": "The code below scores a decision tree on the breast-cancer data with five different random single splits: the accuracy ranges from 89.5% to 95.6% depending only on the split. 5-fold stratified cross-validation gives 92.6% ± 2.5%. A time-ordered example shows TimeSeriesSplit always training on the past.",
            "pros": ["Uses every row for both training and validation", "Gives a spread, not just a number", "Standard and easy with scikit-learn"],
            "cons": ["k times the training cost", "Plain k-fold is wrong for grouped or time-ordered data", "Still not a substitute for a final held-out test set"],
            "mistakes": [
                "Preprocessing (scaling, selecting, imputing) before splitting, so folds leak into each other.",
                "Using plain k-fold on time series: the model sees the future.",
                "Tuning on cross-validation and then reporting that same score as the final result.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, TimeSeriesSplit
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
tree = DecisionTreeClassifier(max_depth=4, random_state=0)
single = []
for seed in range(5):
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=seed)
    single.append(tree.fit(X_tr, y_tr).score(X_va, y_va))
print("five single random splits:", np.round(single, 3))

# %%
scores = cross_val_score(tree, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
print("5-fold stratified scores: ", np.round(scores, 3))
print(f"cross-validated accuracy:  {scores.mean():.3f} +/- {scores.std():.3f}")

# %%
for i, (tr, va) in enumerate(TimeSeriesSplit(n_splits=4).split(np.arange(20))):
    print(f"time split {i + 1}: train rows {tr.min()}-{tr.max()}, validate rows {va.min()}-{va.max()}")''',
            "questions": [
                ("Why stratify the folds?", "So every fold has the same class proportions as the whole dataset. Otherwise some folds may have very few or no examples of a rare class, giving noisy or meaningless scores."),
                ("What is nested cross-validation?", "An outer loop estimates performance, and an inner loop inside each outer training set tunes hyperparameters. It gives an unbiased estimate of a tuned model."),
                ("Why can't you shuffle time-series data for cross-validation?", "Training on future rows and validating on past ones leaks information that will not exist at prediction time; the score becomes optimistic."),
            ],
            "mcq": [
                ("In 5-fold CV, each row is used for validation...", ["0 times", "exactly once", "5 times", "randomly"], 1, "Each fold is held out once."),
                ("For data with several rows per patient, use...", ["KFold", "GroupKFold", "LeaveOneOut", "no CV"], 1, "It keeps each patient's rows in one fold."),
                ("Cross-validation mainly reduces...", ["training time", "the variance of the performance estimate", "the number of features", "the model size"], 1, "Averaging k scores gives a steadier estimate."),
            ],
        },
        {
            "slug": "06_Data_Leakage",
            "title": "Data Leakage",
            "line": "a score that is too good to be true usually is",
            "time": 13,
            "meaning": "**Data leakage** happens when information that would not be available at prediction time sneaks into training or into the evaluation. The result is a model that looks excellent in testing and fails in real use.\n\nTwo common kinds:\n\n- **Train-test contamination:** a step that learns from data (scaling, imputing, feature selection, target encoding, oversampling) is fitted on all rows before splitting, so the validation rows influence the model.\n- **Target leakage:** a feature that is only known after the outcome, or is computed from the target (for example, \"treatment given\" when predicting the diagnosis).",
            "why": [
                "It is one of the most common reasons real projects fail after deployment.",
                "It makes every comparison and every reported number untrustworthy.",
                "It is easy to cause and hard to notice without discipline.",
            ],
            "how": [
                "Split the data first; put every learned step inside a **Pipeline** so it is fitted on training folds only.",
                "For each feature, ask: \"Would I know this at the moment I make the prediction?\"",
                "Split by group (patient, user) and by time where relevant.",
                "Be suspicious of near-perfect scores; check feature importances for surprises.",
            ],
            "visual": "ml-leakage",
            "notice": "**Try this:** the features are pure random numbers, so honest accuracy must be about 50%. Selecting the top 10 features on all rows first gives about 87% cross-validated accuracy; doing the same selection inside each fold gives about 47%. Lower the number of random features to 100: the leak shrinks but does not go away.",
            "io": ("A modelling pipeline and its evaluation", "An honest performance estimate (or a warning that the estimate is inflated)"),
            "formula": "\\text{honest: } \\hat{f} = \\text{fit}\\big(\\text{prep fitted on } D_{\\text{train}}\\big), \\quad \\text{score on } D_{\\text{val}} \\text{ that was never seen by any fitted step}",
            "symbols": [("D_{\\text{train}}, D_{\\text{val}}", "training and validation rows"), ("\\text{prep}", "any step that learns from data: scaler, imputer, selector, encoder")],
            "when": [
                "Always: every evaluation should be checked for leakage.",
                "Especially with many features and few rows, with time-ordered or grouped data, and with heavy preprocessing.",
            ],
            "example": "The code below repeats the visual's experiment with scikit-learn on 100 rows and 5,000 random features: selecting features before cross-validation scores 85%, while the same steps inside a Pipeline score 48% (chance). A second example adds a feature computed from the target and the score jumps to 100%.",
            "pros": ["Pipelines make the correct approach automatic", "Leak checks are cheap", "Prevents embarrassing production failures"],
            "cons": ["Leaks are easy to miss", "Some leaks (time, groups) need domain knowledge to spot", "Correct evaluation often gives lower, less exciting scores"],
            "mistakes": [
                "Scaling or imputing the whole dataset before train_test_split.",
                "Oversampling (SMOTE) before splitting, so copies of a row appear in both train and validation.",
                "Random splits on data with duplicates, patients or time order.",
            ],
            "code": '''import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 5000))            # pure noise
y = rng.integers(0, 2, size=100)            # random labels: nothing to learn

X_leaky = SelectKBest(f_classif, k=20).fit_transform(X, y)   # selection saw every row
leaky = cross_val_score(LogisticRegression(max_iter=1000), X_leaky, y, cv=5).mean()
honest = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)), X, y, cv=5).mean()
print(f"selection before CV (leaky): {leaky:.3f}")
print(f"selection inside CV (pipeline): {honest:.3f}")

# %%
# target leakage: a column computed from the outcome
leak_col = y + rng.normal(0, 0.1, size=100)
X_target_leak = np.c_[X[:, :5], leak_col]
print("with a target-derived feature:", cross_val_score(LogisticRegression(), X_target_leak, y, cv=5).mean())''',
            "questions": [
                ("Give an example of target leakage in a hospital dataset.", "Predicting whether a patient has pneumonia using \"took antibiotics\": antibiotics are given after the diagnosis, so the feature reveals the answer and will not be available when the prediction is needed."),
                ("How does a Pipeline prevent leakage?", "Inside cross-validation, the whole pipeline is fitted on the training folds only, so the scaler, imputer or selector never sees the validation fold."),
                ("Your model scores 99.8%. What do you check?", "Duplicates between train and test, features that are only known after the outcome, IDs or timestamps that encode the label, preprocessing fitted before the split, and group or time splitting."),
            ],
            "mcq": [
                ("Which step must be fitted inside cross-validation?", ["loading the CSV", "feature selection", "printing the shape", "setting a random seed"], 1, "It learns from the labels."),
                ("Fitting a scaler on all rows before splitting is...", ["fine", "train-test contamination", "target leakage", "stratification"], 1, "Validation rows influence the scaling statistics."),
                ("A feature known only after the outcome causes...", ["target leakage", "underfitting", "class imbalance", "scaling problems"], 0, "It will not exist at prediction time."),
            ],
        },
        {
            "slug": "07_Class_Imbalance",
            "title": "Class Imbalance",
            "line": "when one class is rare, accuracy lies and the model ignores it",
            "time": 14,
            "meaning": "A dataset is **imbalanced** when one class is much rarer than the other: 1 fraud in 1,000 payments, 2% positive tests. A model that always predicts the common class gets very high accuracy and is useless. Ordinary training also tends to sacrifice the rare class because it contributes little to the total loss.\n\nCommon fixes:\n\n- **Better metrics:** recall, precision, F1, PR-AUC instead of accuracy.\n- **Class weights:** make mistakes on the rare class cost more.\n- **Threshold moving:** lower the decision threshold for the rare class.\n- **Resampling:** oversample the rare class (or SMOTE), or undersample the common one, on training data only.",
            "why": [
                "Most important real problems are imbalanced: fraud, disease, defects, churn.",
                "Without care, the model reports 99% accuracy and catches almost nothing.",
                "The right fix depends on the cost of misses versus false alarms.",
            ],
            "how": [
                "Measure the imbalance and pick a suitable metric (recall at a precision floor, F1, PR-AUC).",
                "Use stratified splits so every fold has rare examples.",
                "Try class_weight=\"balanced\" or threshold tuning on the validation set first: cheap and effective.",
                "Try resampling inside the training folds only.",
            ],
            "visual": "ml-imbalance",
            "notice": "**Try this:** with 5% orange points, always saying \"blue\" already scores 95.2%. The plain model gets 96.3% accuracy but catches only 37.5% of orange points. Switch to *class weights*: recall jumps to 86% and accuracy drops to 88%. *Threshold 0.2* sits in between. Accuracy hides all of this.",
            "io": ("A training set where one class is rare", "A model (and threshold) tuned to catch the rare class at an acceptable false-alarm rate"),
            "formula": "w_c = \\frac{n}{K \\, n_c}, \\qquad \\text{loss} = -\\frac{1}{n}\\sum_{i} w_{y_i} \\log p_{i, y_i}",
            "symbols": [("w_c", "weight for class c (scikit-learn's \"balanced\" rule)"), ("n_c", "number of training rows in class c"), ("K", "number of classes")],
            "when": [
                "Any time the rare class is the one you care about.",
                "**Class weights / threshold:** first choice, no data copying.",
                "**Resampling:** when the model has no class_weight option, or as an experiment.",
            ],
            "example": "In the code below (3.5% positives), always predicting \"negative\" already scores 96.5% accuracy. A plain logistic regression scores 96.7% but catches only 9% of the positives. class_weight=\"balanced\" catches 68% at the cost of many false alarms (precision 10%), and moving the threshold to 0.15 lands in between (precision 37%, recall 35%) with the best F1. Which one is right depends on what a miss and a false alarm cost.",
            "pros": ["Simple fixes (weights, thresholds) work well", "Proper metrics make the trade-off visible", "Resampling works with any model"],
            "cons": ["Every fix trades precision for recall", "Oversampling can overfit to copied rows", "Undersampling throws data away"],
            "mistakes": [
                "Judging the model by accuracy.",
                "Resampling before the train/test split (leakage).",
                "Balancing the test set: it must reflect the real-world class ratio.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

X, y = make_classification(n_samples=10000, n_features=8, n_informative=3, weights=[0.97], class_sep=0.7, random_state=3)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
print("positives in training data:", y_tr.sum(), "of", len(y_tr))

def report(name, pred):
    print(f"{name:22s} acc {accuracy_score(y_te, pred):.3f}  precision {precision_score(y_te, pred, zero_division=0):.3f}  "
          f"recall {recall_score(y_te, pred):.3f}  F1 {f1_score(y_te, pred):.3f}")

report("always negative", np.zeros_like(y_te))
plain = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
report("plain", plain.predict(X_te))

# %%
weighted = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_tr, y_tr)
report("class_weight=balanced", weighted.predict(X_te))
report("plain, threshold 0.15", (plain.predict_proba(X_te)[:, 1] >= 0.15).astype(int))''',
            "questions": [
                ("Why is accuracy misleading on imbalanced data?", "The majority class dominates the count. A model that never predicts the rare class can still score very high accuracy while being useless for the task."),
                ("Class weights or oversampling?", "Class weights change the loss directly without copying data and are usually tried first. Oversampling works for models without weight support but can overfit to repeated examples."),
                ("Should you balance the test set?", "No. The test set should reflect the real class ratio so the metrics describe real-world performance."),
            ],
            "mcq": [
                ("1% of transactions are fraud. Predicting \"not fraud\" always gives accuracy...", ["1%", "50%", "99%", "0%"], 2, "It is right on every non-fraud case."),
                ("class_weight=\"balanced\" mainly increases...", ["precision", "recall on the rare class", "training data size", "the number of features"], 1, "Rare-class mistakes cost more, so the model flags more of them."),
                ("Resampling must be applied to...", ["the whole dataset", "the test set", "training data only (inside folds)", "the labels only"], 2, "Otherwise copies leak into validation."),
            ],
        },
    ],
}
