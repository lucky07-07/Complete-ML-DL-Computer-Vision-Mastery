"""Chapter 01: Fundamentals."""

CHAPTER = {
    "folder": "01_Fundamentals",
    "title": "01 - Machine Learning Fundamentals",
    "intro": "What machine learning is, how a model learns from examples, and the habits that keep a model honest: features and labels, train/validation/test splits, overfitting and the full workflow.",
    "lessons": [
        {
            "slug": "01_What_is_Machine_Learning",
            "title": "What is Machine Learning?",
            "line": "rules written by people vs rules learned from examples; AI, ML and deep learning",
            "time": 12,
            "meaning": "**Machine learning (ML)** means a computer finds a rule from **examples** instead of a person writing the rule by hand. You show it many inputs together with the right answers, and it works out the pattern that links them. Later it uses that pattern on inputs it has never seen.\n\n*Analogy:* nobody gave you a written rule for telling cats from dogs. You saw lots of both, and your brain found the pattern. ML does the same with numbers.",
            "why": [
                "Some rules are too hard to write down (what makes a face a face?).",
                "Rules change: spam tricks change every month, and a learned rule can be retrained on new examples.",
                "Data is cheap and plentiful, so letting the computer find the rule saves human effort.",
            ],
            "how": [
                "Collect **examples**: inputs together with the correct answers.",
                "Pick a **model**: a family of possible rules, such as \"spam if links > some number\".",
                "**Train**: try settings of the rule and keep the one that makes the fewest mistakes on the examples.",
                "**Use** the learned rule on new inputs and check how often it is right.",
            ],
            "visual": "ml-what-is-ml",
            "notice": "**Try this:** the dashed black line is a rule a person guessed (spam if more than 7 links). Press play: the blue line is the rule the computer learns from the examples. Move the *examples to learn from* slider down to 4 and up to 60 and watch the accuracy on 400 new emails. Few examples can mislead the learner; more examples usually help.",
            "io": ("Examples with answers (emails + spam/not spam)", "A rule (model) that labels new emails"),
            "formula": "\\hat{y} = f_\\theta(x), \\qquad \\theta^* = \\arg\\min_\\theta \\sum_{i=1}^{n} \\text{mistake}\\big(f_\\theta(x_i),\\, y_i\\big)",
            "symbols": [("x", "the input (for example, the number of links)"), ("y", "the correct answer"), ("\\hat{y}", "the model's guess"), ("\\theta", "the settings the model learns (here, the cut-off)")],
            "when": [
                "There is a pattern, but it is hard to write as rules.",
                "You have (or can collect) enough examples with correct answers.",
                "Small mistakes are acceptable, or a person checks the important cases.",
            ],
            "example": "An email service sees millions of emails that users marked as spam. A model learns which words, links and senders go with spam, and filters new emails before anyone sees them.",
            "pros": ["Finds patterns too complex to write by hand", "Improves when you add more data", "Can be retrained when the world changes"],
            "cons": ["Needs many good examples", "Can learn wrong patterns from biased data", "Its rule can be hard to explain"],
            "mistakes": [
                "Using ML when a simple fixed rule already works perfectly (for example, checking if a number is even).",
                "Judging the model on the same examples it learned from.",
                "Thinking AI, ML and deep learning are the same thing. Deep learning is a part of ML, and ML is a part of AI.",
            ],
            "code": '''import numpy as np
rng = np.random.default_rng(3)

# 200 emails: number of links, and whether it is spam (1) or not (0)
spam = rng.integers(0, 2, 200)
links = np.clip(np.where(spam == 1, 6, 2.3) + rng.normal(0, 1.5, 200), 0, 10)

# Traditional programming: a person writes the rule
hand_rule = lambda x: (x > 7).astype(int)
print("hand-written rule accuracy:", (hand_rule(links) == spam).mean())

# %%
# Machine learning: try every cut-off and keep the best one on the examples
cutoffs = np.arange(0, 10, 0.1)
errors = [((links > t).astype(int) != spam).sum() for t in cutoffs]
best = cutoffs[int(np.argmin(errors))]
print("learned cut-off: links >", round(best, 1))
print("learned rule accuracy:", ((links > best).astype(int) == spam).mean())

# %%
# The same idea with scikit-learn: a one-question decision tree
from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier(max_depth=1).fit(links.reshape(-1, 1), spam)
print("sklearn cut-off:", round(model.tree_.threshold[0], 2))
print("prediction for emails with 1 and 9 links:", model.predict([[1], [9]]))''',
            "questions": [
                ("What is the difference between traditional programming and machine learning?", "In traditional programming a person writes the rule and the computer applies it to data. In machine learning the computer receives data and answers, and produces the rule itself."),
                ("How are AI, ML and deep learning related?", "AI is the broad goal of machines doing smart tasks. ML is one way to get there, by learning from data. Deep learning is a kind of ML that uses large neural networks."),
                ("When would you not use machine learning?", "When an exact rule is known and simple, when there is too little data, or when every single mistake is unacceptable and the decision must be fully explainable."),
            ],
            "mcq": [
                ("In machine learning, what does the computer produce?", ["The data", "The answers for the training data", "The rule (model)", "The hardware"], 2, "It is given data and answers, and it outputs the rule."),
                ("Which is a subset of the other?", ["AI is part of deep learning", "Deep learning is part of machine learning", "ML is part of deep learning", "They are unrelated"], 1, "Deep learning is one family of ML methods, and ML is part of AI."),
                ("Why judge a model on new emails, not the training emails?", ["New emails are shorter", "It already saw the training emails, so they flatter it", "Training emails have no labels", "It is faster"], 1, "We care about how it does on data it has not seen."),
            ],
        },
        {
            "slug": "02_How_Machines_Learn",
            "title": "How Machines Learn: the Training Loop",
            "line": "predict, measure the error, adjust, repeat; parameters vs hyperparameters; training vs inference",
            "time": 15,
            "meaning": "A model **learns** by repeating a loop: make a guess, measure how wrong it was (the **loss**), and nudge its numbers (the **parameters**) to be a little less wrong. After enough rounds the guesses become good. Using the finished model on new inputs is called **inference**.\n\n*Analogy:* tuning a guitar string. Pluck, listen how far off it is, turn the peg a little, and pluck again.",
            "why": [
                "It turns \"find the best rule\" into many small, easy steps.",
                "The same loop trains a straight line and a billion-parameter network.",
                "It separates what the model learns (parameters) from what you choose (hyperparameters).",
            ],
            "how": [
                "**Predict:** run the inputs through the model with its current parameters.",
                "**Measure:** compare predictions to the true answers with a loss, such as the average squared error.",
                "**Adjust:** move each parameter a small step in the direction that lowers the loss. The step size is the **learning rate**.",
                "**Repeat** until the loss stops falling.",
                "**Inference:** freeze the parameters and predict for new inputs.",
            ],
            "visual": "ml-learning-loop",
            "notice": "**Try this:** watch the three boxes light up in turn and the loss curve fall. Raise the *learning rate* and the line jumps around; lower it and learning crawls. At the end, change *new student: hours studied* to see inference: the frozen model just computes an answer, with no more learning.",
            "io": ("Training examples, a starting guess for the parameters", "Learned parameters, then predictions for new inputs"),
            "formula": "w \\leftarrow w - \\eta \\, \\frac{\\partial L}{\\partial w}, \\qquad L = \\frac{1}{n}\\sum_{i=1}^n (\\hat{y}_i - y_i)^2",
            "symbols": [("w", "a parameter the model learns"), ("\\eta", "the learning rate (a hyperparameter you choose)"), ("L", "the loss: how wrong the model is on average"), ("\\partial L / \\partial w", "which way, and how strongly, the loss changes when w changes")],
            "when": [
                "Any model with numbers to learn: linear models, neural networks, boosting.",
                "When there is no direct formula for the best parameters, or the data is too big for one.",
            ],
            "example": "A model predicts exam marks from study hours. It starts with a flat guess of 50 marks for everyone. After each loop it raises the slope a little, until the line passes through the cloud of students. Then it predicts about 73 marks for a new student who studied 6 hours.",
            "pros": ["Simple and general", "Works on huge datasets in small batches", "Loss curve shows progress clearly"],
            "cons": ["Learning rate must be chosen well", "Can stop at a poor solution on bumpy losses", "Needs many rounds for big models"],
            "mistakes": [
                "Confusing parameters (learned, like the slope) with hyperparameters (chosen by you, like the learning rate).",
                "Setting the learning rate too high, so the loss explodes instead of falling.",
                "Continuing to train while the loss on held-out data goes up.",
            ],
            "code": '''import numpy as np
rng = np.random.default_rng(0)
hours = rng.uniform(0, 10, 40)
marks = 35 + 6 * hours + rng.normal(0, 5, 40)

w, b, lr = 0.0, 50.0, 0.01          # parameters w, b; hyperparameter lr
for step in range(2001):
    pred = w * hours + b             # 1. predict
    err = pred - marks
    loss = (err ** 2).mean()         # 2. measure
    w -= lr * 2 * (err * hours).mean()   # 3. adjust
    b -= lr * 2 * err.mean()
    if step in (0, 10, 100, 500, 2000):
        print(f"step {step:4d}  loss {loss:8.2f}  w {w:5.2f}  b {b:6.2f}")

# %%
# Inference: the parameters are frozen, we only compute
print("predicted marks for 6 hours:", round(w * 6 + b, 1))

# %%
# The learning rate matters: too big and the loss blows up
w2, b2 = 0.0, 50.0
for step in range(6):
    err = w2 * hours + b2 - marks
    w2 -= 0.05 * 2 * (err * hours).mean(); b2 -= 0.05 * 2 * err.mean()
    print("lr 0.05, step", step, "loss", round(((w2 * hours + b2 - marks) ** 2).mean()))''',
            "questions": [
                ("What is the difference between a parameter and a hyperparameter?", "A parameter is learned from data during training (like a weight). A hyperparameter is set by you before training (like the learning rate or the number of trees)."),
                ("What happens if the learning rate is too large or too small?", "Too large: the steps overshoot and the loss can grow without limit. Too small: training is very slow and may stop before reaching a good solution."),
                ("What is the difference between training and inference?", "Training changes the parameters to lower the loss. Inference keeps the parameters fixed and only computes predictions for new inputs."),
            ],
            "mcq": [
                ("Which of these is a hyperparameter?", ["The slope learned by the model", "The learning rate", "The bias learned by the model", "The model's prediction"], 1, "You choose the learning rate; the model learns the slope and bias."),
                ("What does the loss measure?", ["How fast training runs", "How wrong the predictions are", "How many features there are", "The size of the dataset"], 1, "A lower loss means predictions closer to the true answers."),
                ("During inference the model...", ["updates its weights", "computes the loss", "only makes predictions", "collects new labels"], 2, "Inference uses the frozen model."),
            ],
        },
        {
            "slug": "03_Features_and_Labels",
            "title": "Features and Labels",
            "line": "the inputs a model reads and the answer it predicts; regression vs classification",
            "time": 12,
            "meaning": "A **feature** is one measurable fact about an example, such as a house's size. The **label** (or **target**) is the answer we want to predict, such as its price. A dataset is a table: each **row** is one example and each **column** is a feature, with the label in its own column.\n\nIf the label is a number, the task is **regression**. If the label is a category (spam / not spam), the task is **classification**.",
            "why": [
                "A model can only use what is in its features; good features matter more than clever models.",
                "Knowing the label type tells you which algorithms and metrics to use.",
                "Spotting a feature that secretly contains the answer prevents fake results.",
            ],
            "how": [
                "Write down the question you want answered: that is the label.",
                "List facts that are known **before** the answer and could help: those are the features.",
                "Turn each feature into a number (sizes stay numbers, colours become 0/1 columns).",
                "Check each feature against the label, for example with a scatter plot or a correlation.",
            ],
            "visual": "ml-features-labels",
            "notice": "**Try this:** pick different features with *feature to plot*. Size and rooms line up with price (a strong correlation, r close to 1); the house number does not. A useful feature makes the label easier to guess.",
            "io": ("A table of features X (one row per example)", "The label y for each row"),
            "formula": "X = \\begin{bmatrix} x_{11} & \\cdots & x_{1d} \\\\ \\vdots & & \\vdots \\\\ x_{n1} & \\cdots & x_{nd} \\end{bmatrix}, \\qquad y = \\begin{bmatrix} y_1 \\\\ \\vdots \\\\ y_n \\end{bmatrix}",
            "symbols": [("n", "number of examples (rows)"), ("d", "number of features (columns)"), ("x_{ij}", "feature j of example i"), ("y_i", "the label of example i")],
            "when": [
                "Every supervised learning problem starts by naming its features and label.",
                "Unsupervised learning uses features only, with no label.",
            ],
            "example": "To predict diabetes progression one year ahead, features are age, sex, body-mass index, blood pressure and six blood tests; the label is a disease score. This is scikit-learn's built-in diabetes dataset.",
            "pros": ["A simple table works with almost every algorithm", "Clear features make models easier to explain"],
            "cons": ["Real data needs cleaning and encoding first", "A missing important feature limits every model"],
            "mistakes": [
                "Using a feature that is only known after the answer (for example, \"refund issued\" to predict fraud). This is data leakage.",
                "Treating ID numbers or row numbers as useful features.",
                "Calling a 0/1 label a regression target and predicting 0.37 without meaning to.",
            ],
            "code": '''from sklearn.datasets import load_diabetes
data = load_diabetes(as_frame=True)
X, y = data.data, data.target
print("rows (examples):", X.shape[0], " columns (features):", X.shape[1])
print("feature names:", list(X.columns))
print(X.head(3).round(3))
print("first three labels:", y.head(3).tolist())

# %%
# Which single feature lines up best with the label?
corr = X.corrwith(y).sort_values(key=abs, ascending=False)
print(corr.round(2))

# %%
# Regression or classification? Look at the label.
print("label type:", y.dtype, " distinct values:", y.nunique(), "-> regression")''',
            "questions": [
                ("What is the difference between a feature and a label?", "Features are the inputs the model reads; the label is the answer it must predict. In a table, features are the input columns and the label is the target column."),
                ("How do you tell regression from classification?", "Look at the label: a continuous number (price, temperature) is regression; a category from a fixed set (cat/dog, yes/no) is classification."),
                ("Why is a feature known only after the outcome dangerous?", "It leaks the answer. The model looks great in testing but fails in real use, where that feature is not available yet."),
            ],
            "mcq": [
                ("Predicting tomorrow's temperature in °C is...", ["classification", "regression", "clustering", "reinforcement learning"], 1, "The label is a continuous number."),
                ("In a data table, one row is usually...", ["one feature", "one example", "the label", "the model"], 1, "Each row is one example; columns are features."),
                ("Which is the worst feature for predicting house price?", ["floor area", "number of rooms", "the house's ID number", "distance to the city centre"], 2, "An ID number has no real link to the price."),
            ],
        },
        {
            "slug": "04_Train_Validation_Test",
            "title": "Training, Validation and Test Sets",
            "line": "splitting data so the score you report is honest",
            "time": 14,
            "meaning": "We split the data into three parts. The **training set** is what the model learns from. The **validation set** is used to choose between models and settings. The **test set** is locked away and used **once**, at the very end, to report how well the final model works on new data.\n\n*Analogy:* homework problems (training), mock exams to decide how to study (validation), and the real exam (test).",
            "why": [
                "A model always looks good on the data it learned from; we need unseen data to measure it.",
                "Choosing settings with the test set makes the test score too optimistic.",
                "A clean split is the only way to trust a reported number.",
            ],
            "how": [
                "**Shuffle** the rows so each part looks like the whole dataset.",
                "Cut it, for example 60% train, 20% validation, 20% test.",
                "Train each candidate model on the training set.",
                "Pick the candidate with the best **validation** score.",
                "Score the chosen model **once** on the test set and report that number.",
            ],
            "visual": "ml-data-split",
            "notice": "**Try this:** move the *validation share* slider to 0. Now the model is chosen by training error, which always prefers the wiggliest curve, and the test error at the end gets worse. With a validation set the choice is sensible.",
            "io": ("One dataset", "Three disjoint parts: train, validation, test"),
            "formula": "D = D_{\\text{train}} \\cup D_{\\text{val}} \\cup D_{\\text{test}}, \\qquad \\text{pick } m^* = \\arg\\min_m \\text{Err}_{\\text{val}}(m), \\ \\text{report } \\text{Err}_{\\text{test}}(m^*)",
            "symbols": [("D", "the full dataset"), ("m", "one candidate model or setting"), ("\\text{Err}", "the error measured on that part")],
            "when": [
                "Always, before you train anything.",
                "With little data, replace the single validation set with cross-validation (see Model Evaluation).",
                "With time-ordered data, split by time: train on the past, test on the future.",
            ],
            "example": "A bank has 10,000 past loans. It trains on 6,000, tries ten models and keeps the one with the best validation score on 2,000, and quotes the score on the final 2,000 loans in its report.",
            "pros": ["Simple and fast", "Gives an honest estimate of real-world performance"],
            "cons": ["Uses data that could have been used for training", "With small data, the scores vary a lot by split"],
            "mistakes": [
                "Looking at the test score many times and tweaking the model after each look.",
                "Scaling or cleaning the data using statistics from all rows before splitting (leakage).",
                "Random splits for time series, which let the model peek at the future.",
            ],
            "code": '''import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

rng = np.random.default_rng(1)
x = rng.uniform(-1, 1, 120).reshape(-1, 1)
y = np.sin(3 * x).ravel() + rng.normal(0, 0.3, 120)

# 60 / 20 / 20 split: first take the test set away, then split the rest
x_rest, x_test, y_rest, y_test = train_test_split(x, y, test_size=0.2, random_state=0)
x_tr, x_val, y_tr, y_val = train_test_split(x_rest, y_rest, test_size=0.25, random_state=0)
print("train", len(x_tr), " validation", len(x_val), " test", len(x_test))

# %%
# Choose the polynomial degree with the validation set
scores = {}
for d in [1, 2, 3, 5, 9, 15]:
    m = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(x_tr, y_tr)
    print(f"degree {d:2d}  train MSE {mean_squared_error(y_tr, m.predict(x_tr)):.3f}"
          f"  validation MSE {mean_squared_error(y_val, m.predict(x_val)):.3f}")

    scores[d] = mean_squared_error(y_val, m.predict(x_val))

# %%
best = min(scores, key=scores.get)
print("chosen degree:", best)
final = make_pipeline(PolynomialFeatures(best), LinearRegression()).fit(x_rest, y_rest)
print("test MSE, measured once:", round(mean_squared_error(y_test, final.predict(x_test)), 3))''',
            "questions": [
                ("Why do we need a validation set if we already have a test set?", "Choosing models uses up the data you choose with. If you choose with the test set, its score is no longer an unbiased estimate. The validation set absorbs the choosing, so the test set stays fresh."),
                ("How would you split time-series data?", "By time: train on earlier periods, validate on a later period, test on the latest. Random shuffling would let the model learn from the future."),
                ("What is a typical split, and when would you change it?", "Around 60/20/20 or 70/15/15. With millions of rows a 1% test set is plenty; with very little data use cross-validation instead."),
            ],
            "mcq": [
                ("Which set is used to choose hyperparameters?", ["training", "validation", "test", "none"], 1, "Validation guides choices; test is kept for the final report."),
                ("How many times should you look at the test score while developing?", ["after every change", "once, at the end", "never", "ten times"], 1, "Each look leaks a little information into your choices."),
                ("Why shuffle before a random split?", ["to make training faster", "so each part looks like the whole dataset", "to remove labels", "to add noise"], 1, "Sorted data would put different kinds of rows into different parts."),
            ],
        },
        {
            "slug": "05_Overfitting_and_Bias_Variance",
            "title": "Underfitting, Overfitting and the Bias-Variance Trade-off",
            "line": "too simple, too complex, and the sweet spot in between",
            "time": 16,
            "meaning": "**Underfitting** means the model is too simple to capture the pattern: it does badly even on training data. **Overfitting** means the model is so flexible that it memorises the noise in the training data: it does great on training data and badly on new data.\n\n**Bias** is error from wrong assumptions (too simple). **Variance** is error from being too sensitive to the exact training sample (too complex). Making a model more flexible lowers bias but raises variance; the best model balances the two.",
            "why": [
                "It explains why a model with 100% training accuracy can still be useless.",
                "It tells you what to do next: more complexity, or more data and regularisation.",
                "Almost every tuning decision is a bias-variance decision.",
            ],
            "how": [
                "Train models of increasing complexity (for example, polynomial degree 1 to 12).",
                "Measure the error on training data and on held-out data for each one.",
                "Training error keeps falling as complexity grows.",
                "Held-out error falls, then rises again: the bottom of that U is the sweet spot.",
            ],
            "visual": "ml-bias-variance",
            "notice": "**Try this:** set *model complexity* to 1: all six fitted curves agree with each other but miss the shape (high bias). Set it to 12: the curves are wild and disagree (high variance). The right panel shows the training error falling while the test error makes a U.",
            "io": ("Models of different complexity", "Training and test error for each, and the best complexity"),
            "formula": "\\mathbb{E}\\big[(y - \\hat{f}(x))^2\\big] = \\text{Bias}[\\hat f(x)]^2 + \\text{Var}[\\hat f(x)] + \\sigma^2",
            "symbols": [("\\hat f", "the model trained on one random training set"), ("\\text{Bias}", "how far the average model is from the truth"), ("\\text{Var}", "how much the model changes between training sets"), ("\\sigma^2", "noise in the labels that no model can remove")],
            "when": [
                "High training error: underfitting. Use a richer model or better features.",
                "Low training error but high validation error: overfitting. Get more data, regularise, or simplify.",
            ],
            "example": "A student who memorises last year's answers (overfitting) fails when the questions change. A student who only learned \"the answer is usually C\" (underfitting) fails both. A student who learned the method does well on both.",
            "pros": ["Gives a clear diagnosis from two numbers", "Guides what to try next"],
            "cons": ["The clean U-shape can blur with very large models and data", "The decomposition is exact only for squared error"],
            "mistakes": [
                "Celebrating a high training score.",
                "Adding complexity to fix overfitting (it makes it worse).",
                "Fixing underfitting by collecting more data alone; a too-simple model stays too simple.",
            ],
            "code": '''import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

rng = np.random.default_rng(7)
f = lambda x: np.sin(4.5 * x)
x_tr = rng.uniform(-1, 1, 20).reshape(-1, 1); y_tr = f(x_tr).ravel() + rng.normal(0, 0.3, 20)
x_te = rng.uniform(-1, 1, 500).reshape(-1, 1); y_te = f(x_te).ravel() + rng.normal(0, 0.3, 500)

for d in [1, 2, 3, 5, 8, 12]:
    m = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(x_tr, y_tr)
    tr = mean_squared_error(y_tr, m.predict(x_tr)); te = mean_squared_error(y_te, m.predict(x_te))
    print(f"degree {d:2d}  train {tr:6.3f}  test {te:8.3f}")

# %%
# Refit degree 1 and degree 12 on 50 fresh training sets and look at the predictions at x = 0.35
for d in [1, 12]:
    preds = []
    for s in range(50):
        r = np.random.default_rng(100 + s)
        xs = r.uniform(-1, 1, 20).reshape(-1, 1); ys = f(xs).ravel() + r.normal(0, 0.3, 20)
        preds.append(make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(xs, ys).predict([[0.35]])[0])
    preds = np.array(preds)
    print(f"degree {d:2d}: bias^2 {(preds.mean() - f(0.35)) ** 2:.3f}   variance {preds.var():.3f}")''',
            "questions": [
                ("How do you recognise overfitting from numbers?", "Training error is low but validation or test error is much higher. The gap between them is the warning sign."),
                ("Name three ways to reduce overfitting.", "Get more training data, add regularisation (such as ridge or dropout), use a simpler model, or stop training early."),
                ("Explain bias and variance in one sentence each.", "Bias is error because the model's assumptions are too simple. Variance is error because the model changes a lot when the training data changes."),
            ],
            "mcq": [
                ("Training error 2%, test error 30%. This is...", ["underfitting", "overfitting", "a perfect model", "data with no noise"], 1, "A big gap between training and test error is overfitting."),
                ("Increasing model complexity usually...", ["raises bias and lowers variance", "lowers bias and raises variance", "lowers both", "raises both"], 1, "More flexible models fit better but become more sensitive."),
                ("Which error can no model remove?", ["bias", "variance", "label noise", "training error"], 2, "Noise in the labels is random; the best possible model still pays it."),
            ],
        },
        {
            "slug": "06_The_ML_Workflow",
            "title": "The Machine Learning Workflow",
            "line": "from a question to a deployed model, and back again",
            "time": 14,
            "meaning": "Real ML projects follow the same loop of stages: **define the problem**, **collect data**, **clean and explore** it, **engineer features**, **train** models, **evaluate** them, **deploy** the best one, and **monitor** it. When monitoring shows the world has changed, you go back and repeat.",
            "why": [
                "Most project failures come from the early stages (wrong question, bad data), not the algorithm.",
                "A fixed checklist stops you from skipping evaluation or leaking test data.",
                "Models go stale; the loop makes retraining a normal step, not an emergency.",
            ],
            "how": [
                "**Define:** what decision will the model support, and how will success be measured?",
                "**Collect, clean and explore** the data: fix missing values, look at distributions.",
                "**Features:** turn raw columns into useful numbers.",
                "**Train and evaluate:** compare models on validation data, then test once.",
                "**Deploy and monitor:** serve predictions, watch accuracy and input drift, retrain when needed.",
            ],
            "visual": "ml-workflow",
            "notice": "**Try this:** follow the moving token through the eight stages. The orange path at the end shows the most important idea: monitoring sends you back to the start.",
            "io": ("A business question and raw data", "A deployed, monitored model (and a reason to retrain)"),
            "formula": "\\text{pipeline}(x) = \\text{model}\\big(\\text{features}(\\text{clean}(x))\\big)",
            "symbols": [("\\text{clean}", "the same cleaning used in training"), ("\\text{features}", "the same feature steps used in training"), ("\\text{model}", "the trained model")],
            "when": [
                "Every project, small or large.",
                "Use a scikit-learn **Pipeline** so cleaning and features are applied identically at training and at prediction time.",
            ],
            "example": "A hospital wants to flag biopsy results that need a second look. The team defines recall (catch every cancer) as the main metric, cleans 569 records, scales the 30 measurements, trains logistic regression in a pipeline, checks it with cross-validation, tests once, and reviews it every month.",
            "pros": ["Repeatable and easy to review", "Pipelines prevent training/serving mismatch"],
            "cons": ["Takes discipline and time", "Monitoring needs infrastructure"],
            "mistakes": [
                "Starting with the algorithm before defining the metric.",
                "Fitting the scaler on all data before splitting.",
                "Deploying and never checking the model again.",
            ],
            "code": '''from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, accuracy_score

# 1-2. Problem: flag malignant tumours. Data: 569 biopsies, 30 measurements.
X, y = load_breast_cancer(return_X_y=True)
y = 1 - y            # make 1 = malignant
print("examples:", X.shape[0], " features:", X.shape[1], " malignant share:", round(y.mean(), 2))

# 3. Split before anything else
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

# %%
# 4-5. Features + model in one pipeline, checked with 5-fold cross-validation
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
cv = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="recall")
print("cross-validated recall:", cv.round(3), " mean", round(cv.mean(), 3))

# %%
# 6. Test once
pipe.fit(X_tr, y_tr)
pred = pipe.predict(X_te)
print("test accuracy:", round(accuracy_score(y_te, pred), 3), " test recall:", round(recall_score(y_te, pred), 3))

# 7. "Deploy": the pipeline scales and predicts in one call
print("prediction for one new record:", pipe.predict(X_te[:1])[0], " true:", y_te[0])''',
            "questions": [
                ("Why is defining the metric the first step?", "The metric decides which model is \"best\". A cancer screen needs high recall, a spam filter needs high precision; the same model can win on one and lose on the other."),
                ("What is a scikit-learn Pipeline for?", "It chains preprocessing and the model so they are fitted only on training data and applied identically at prediction time, which prevents leakage and mismatch."),
                ("What does monitoring look for after deployment?", "Drops in accuracy (when labels arrive), and drift: new inputs that look different from the training data."),
            ],
            "mcq": [
                ("Which step should come first?", ["training", "defining the problem and metric", "deployment", "hyperparameter tuning"], 1, "Everything else depends on what you are trying to achieve."),
                ("Fitting the scaler on all rows before splitting causes...", ["faster training", "data leakage", "underfitting", "nothing"], 1, "Test-set statistics leak into training."),
                ("Why monitor a deployed model?", ["the code may change by itself", "the real-world data can drift away from the training data", "to make it train faster", "it is not needed"], 1, "When inputs drift, accuracy usually drops."),
            ],
        },
    ],
}
