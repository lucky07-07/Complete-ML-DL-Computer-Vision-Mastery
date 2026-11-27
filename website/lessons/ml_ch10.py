"""Chapter 10: Semi-supervised and self-supervised learning."""

CHAPTER = {
    "folder": "10_Semi_Self_Supervised_Learning",
    "title": "10 - Semi-Supervised and Self-Supervised Learning",
    "intro": "Learning when labels are scarce. Semi-supervised methods use a few labels plus many unlabelled examples (self-training, label propagation). Self-supervised methods invent their own training task from unlabelled data (contrastive learning, masked modelling, BYOL and DINO) and learn features that a small labelled set can then use.",
    "background": "Logistic regression and k-nearest neighbours (chapter 02) are the models used here; the contrastive and masked-modelling code uses a small PyTorch network.",
    "lessons": [
        {
            "slug": "01_Self_Training_and_Pseudo_Labelling",
            "title": "Self-Training and Pseudo-Labelling",
            "line": "the model labels its own most confident guesses and learns from them",
            "time": 14,
            "meaning": "**Self-training** starts with a model trained on the few labelled examples. It then predicts the unlabelled examples, keeps the predictions it is **most confident** about as **pseudo-labels**, adds them to the training set and trains again. Repeat until nothing confident is left.\n\n*Analogy:* a student who has done 10 solved exercises tries 100 unsolved ones, checks only the answers they are very sure of against nothing but their own confidence, and studies those as if they were solved examples. It helps if their confident answers are usually right, and it hurts if they are confidently wrong.",
            "why": [
                "Labels are expensive (a doctor, a lawyer, a translator), but unlabelled data is often cheap.",
                "Works with any classifier that outputs probabilities.",
                "Pseudo-labelling is still used in modern deep learning (for example to label huge image or speech collections).",
            ],
            "how": [
                "Train a model on the labelled examples only.",
                "Predict every unlabelled example and get a confidence (the highest class probability).",
                "Add the examples above a confidence threshold, with their predicted class, to the training set.",
                "Retrain and repeat until no new example passes the threshold (or a round limit).",
                "Evaluate on a test set that was never pseudo-labelled.",
            ],
            "visual": "ml-self-training",
            "notice": "**Try this:** with 6 labels, the 1-nearest-neighbour model scores 72.0%. Watch it add its 10 most confident guesses per round: after 12 rounds it reaches 84.8%, with only 3 wrong pseudo-labels. Raise *added per round* to 60 and it takes uncertain guesses too early; accuracy only reaches 73.3%. Confidence is the safety valve.",
            "io": ("A few labelled examples and many unlabelled ones", "A classifier trained on both, plus a pseudo-label for each unlabelled example it trusted"),
            "formula": "\\hat{y}_i = \\arg\\max_c p(c \\mid x_i), \\quad \\text{add } (x_i, \\hat{y}_i) \\text{ if } \\max_c p(c \\mid x_i) \\ge \\tau",
            "symbols": [("p(c \\mid x_i)", "the model's probability that example i is class c"), ("\\hat{y}_i", "the pseudo-label (the most likely class)"), ("\\tau", "the confidence threshold")],
            "when": [
                "You have a few hundred labels or fewer, and many unlabelled examples from the same distribution.",
                "The base model's confident predictions are usually correct (check on a labelled validation set).",
                "Avoid when classes overlap heavily: confident mistakes then reinforce themselves.",
            ],
            "example": "On the handwritten digits (code below), logistic regression trained on 40 labelled images scores 84.8% on the test set. Self-training with a 0.5 threshold pseudo-labels 1,210 more images (170 of them wrongly) and reaches 88.0%; with 0.7 it reaches 87.8%. With 0.9 the result drops to 81.3%, below the start, and with 0.99 almost nothing passes (3 images), so nothing changes. Training on all 1,257 true labels would give 96.7%, so self-training closed only part of the gap.",
            "pros": ["Simple and model-agnostic", "Uses cheap unlabelled data", "Easy to inspect: pseudo-labels can be audited"],
            "cons": ["Confident mistakes reinforce themselves (confirmation bias)", "Needs calibrated probabilities", "The gain is often modest and depends on the threshold"],
            "mistakes": [
                "Evaluating on data that was pseudo-labelled, which hides the errors.",
                "Assuming a higher threshold is always safer (here 0.9 was worse than 0.5).",
                "Using unlabelled data from a different distribution than the test data.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import SelfTrainingClassifier

X, y = load_digits(return_X_y=True)
X = X / 16.0
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
rng = np.random.default_rng(0)
labelled = rng.choice(len(y_tr), 40, replace=False)
y_partial = np.full(len(y_tr), -1)          # -1 means "no label"
y_partial[labelled] = y_tr[labelled]
print("training rows:", len(y_tr), " labelled:", (y_partial != -1).sum())

make = lambda: LogisticRegression(C=10, max_iter=2000)
base = make().fit(X_tr[labelled], y_tr[labelled])
print("supervised only, 40 labels: test accuracy", round(base.score(X_te, y_te), 3))

# %%
for thr in [0.5, 0.7, 0.9, 0.99]:
    st = SelfTrainingClassifier(make(), threshold=thr, max_iter=20).fit(X_tr, y_partial)
    added = (st.labeled_iter_ > 0).sum()
    wrong = ((st.transduction_ != y_tr) & (st.labeled_iter_ > 0)).sum()
    print(f"threshold {thr}: pseudo-labelled {added:4d}, wrong {wrong:3d}, rounds {st.n_iter_}, test accuracy {st.score(X_te, y_te):.3f}")

# %%
full = make().fit(X_tr, y_tr)
print("all labels (upper bound): test accuracy", round(full.score(X_te, y_te), 3))''',
            "questions": [
                ("What is confirmation bias in self-training?", "If the model confidently mislabels an example, training on that pseudo-label makes it even more confident in the same mistake, and the error spreads to similar examples."),
                ("Why does the threshold matter?", "Too low adds many wrong labels; too high adds almost nothing. The best value depends on how well calibrated the model's probabilities are, so tune it on a labelled validation set."),
                ("What is the difference between self-training and active learning?", "Self-training labels the confident examples itself. Active learning asks a human to label the most uncertain examples."),
            ],
            "mcq": [
                ("A pseudo-label is...", ["a label written by an expert", "the model's own prediction used as a training label", "a random label", "the test label"], 1, "The model labels the example itself."),
                ("Self-training adds examples whose...", ["loss is highest", "confidence is above a threshold", "features are missing", "label is known"], 1, "Only confident guesses are trusted."),
                ("The main risk of self-training is...", ["too few parameters", "confident mistakes reinforcing themselves", "slow inference", "needing a GPU"], 1, "Wrong pseudo-labels feed back into training."),
            ],
        },
        {
            "slug": "02_Label_Propagation",
            "title": "Label Propagation",
            "line": "labels flow along a graph of nearest neighbours",
            "time": 13,
            "meaning": "**Label propagation** builds a **graph**: every example (labelled or not) is a node, connected to its nearest neighbours. Each labelled node holds its label. Then, again and again, every unlabelled node takes on the **average label of its neighbours**, while labelled nodes keep theirs. Labels spread through dense regions and stop at gaps between clusters.\n\n*Analogy:* news spreading in a town. A few people know something; each day, everyone hears it from their neighbours. Neighbourhoods connected by many streets get the news; a neighbourhood across the river, with no bridge, does not.",
            "why": [
                "Uses the shape of the data: points in the same cluster or along the same curve should share a label.",
                "Can label curved clusters that a straight line or a single nearest labelled point gets wrong.",
                "Gives a label to every unlabelled training point at once (transductive learning).",
            ],
            "how": [
                "Connect each point to its k nearest neighbours (or weight every pair by distance).",
                "Put a probability for each class on each node: 1 for its label if labelled, 0 otherwise.",
                "Repeat: each node becomes the weighted average of its neighbours; reset the labelled nodes.",
                "Stop when nothing changes; each node's label is its highest class.",
            ],
            "visual": "ml-label-propagation",
            "notice": "**Try this:** 6 labelled points on two interleaved moons. With 10 neighbours, label propagation gets 87.0% of points right, versus 68.0% for simply taking the nearest labelled point. Drop to 3 neighbours: the graph breaks into islands and only 190 of 200 points receive any label (77%). Raise to 15: accuracy is 88.5%, but 74 edges now cross between the moons, and those bridges are where labels can leak from one moon to the other.",
            "io": ("A few labelled points and many unlabelled ones", "A label (and class probabilities) for every unlabelled point; a model for new points"),
            "formula": "F \\leftarrow D^{-1} W F, \\quad F_{\\text{labelled}} \\leftarrow Y_{\\text{labelled}}",
            "symbols": [("W", "edge weights between points (1 for neighbours, or a distance-based weight)"), ("D", "diagonal matrix of each node's total edge weight, so each update is an average"), ("F", "each node's class probabilities"), ("Y", "the known labels")],
            "when": [
                "Clusters or curved shapes in the data match the classes (the cluster assumption).",
                "Small to medium datasets: the graph grows with the square of the number of points.",
                "Avoid when classes overlap with no gap between them, or distances are meaningless (raw high-dimensional data).",
            ],
            "example": "On two moons with 400 points and only 6 labels (code below), taking the nearest labelled point gets 85.8% right. Label propagation with 7 neighbours gets 98.0% and with 15 gets 98.5%. With 3 neighbours the graph is too sparse (59.5%), and with 60 it connects the moons to each other (90.8%). On the digits with 40 labels, the 1-NN baseline scores 85.2% on the test set, while label propagation labels the unlabelled training images 93.8% correctly and scores 92.8% on the test set.",
            "pros": ["Uses the structure of the unlabelled data", "Handles curved clusters", "Few settings (mainly the number of neighbours)"],
            "cons": ["Memory grows fast with the number of points", "Sensitive to the distance measure and k", "Fails when classes are not separated by a gap"],
            "mistakes": [
                "Choosing k too small (disconnected graph) or too large (edges between classes).",
                "Not scaling features, so one feature dominates the distances.",
                "Running it on raw pixels of large images, where nearest neighbours are not meaningful.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import load_digits, make_moons
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.semi_supervised import LabelPropagation

X, y = make_moons(n_samples=400, noise=0.1, random_state=0)
rng = np.random.default_rng(1)
lab = np.r_[rng.choice(np.where(y == 0)[0], 3, replace=False), rng.choice(np.where(y == 1)[0], 3, replace=False)]
y_partial = np.full(len(y), -1)
y_partial[lab] = y[lab]
knn = KNeighborsClassifier(1).fit(X[lab], y[lab])
print("two moons, 6 labels out of 400 points")
print("  nearest labelled point:            ", round((knn.predict(X) == y).mean(), 3))
for k in [3, 7, 15, 60]:
    lp = LabelPropagation(kernel="knn", n_neighbors=k, max_iter=5000).fit(X, y_partial)
    print(f"  label propagation, {k:2d} neighbours:  ", round((lp.transduction_ == y).mean(), 3))

# %%
X, y = load_digits(return_X_y=True)
X = X / 16.0
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
lab = np.random.default_rng(0).choice(len(y_tr), 40, replace=False)
y_partial = np.full(len(y_tr), -1)
y_partial[lab] = y_tr[lab]
knn = KNeighborsClassifier(1).fit(X_tr[lab], y_tr[lab])
lp = LabelPropagation(kernel="knn", n_neighbors=10, max_iter=5000).fit(X_tr, y_partial)
unl = y_partial == -1
print("digits, 40 labels out of 1257")
print("  1-NN on the 40 labels, test accuracy:    ", round(knn.score(X_te, y_te), 3))
print("  propagated labels on unlabelled rows:    ", round((lp.transduction_[unl] == y_tr[unl]).mean(), 3))
print("  label propagation, test accuracy:        ", round(lp.score(X_te, y_te), 3))''',
            "questions": [
                ("What is the cluster assumption?", "Points connected by a dense path of data probably share a label; class boundaries lie in low-density gaps."),
                ("Why does a small k hurt?", "The graph splits into disconnected pieces; pieces with no labelled point never receive a label (or receive an arbitrary one)."),
                ("What is the difference between label propagation and label spreading?", "Propagation keeps the given labels fixed. Spreading lets them change a little (controlled by alpha), which tolerates noisy labels."),
            ],
            "mcq": [
                ("In label propagation, an unlabelled node becomes...", ["the label of the farthest node", "the average label of its neighbours", "a random label", "the majority class overall"], 1, "Labels flow along the edges."),
                ("Label propagation works best when...", ["classes overlap everywhere", "classes are separated by low-density gaps", "there are no unlabelled points", "features are categorical text"], 1, "That is the cluster assumption."),
                ("Too many neighbours (large k) can...", ["disconnect the graph", "create edges between different classes", "remove the labels", "speed up training"], 1, "Labels then leak across classes."),
            ],
        },
        {
            "slug": "03_Contrastive_Learning",
            "title": "Contrastive Learning (SimCLR and MoCo)",
            "line": "pull two views of the same example together, push the others apart",
            "time": 16,
            "meaning": "**Contrastive learning** is **self-supervised**: it learns useful features from unlabelled data by inventing a task. Take an example, make two randomly changed **views** of it (crop, colour change, noise, hidden pixels). A network turns each view into a vector (an **embedding**). The training goal: the two views of the same example should have similar vectors (a **positive pair**), and views of different examples should be dissimilar (**negatives**). To succeed, the network has to learn what stays the same under the changes, which is usually what the example *is*.\n\n- **SimCLR** uses the other examples in the same batch as negatives (big batches help).\n- **MoCo** keeps a queue of embeddings from earlier batches as negatives, made by a slowly updated copy of the network, so batches can stay small.\n\nAfterwards the projection head is thrown away and a small classifier (a **linear probe**) is trained on the features with a few labels.",
            "why": [
                "Uses unlabelled data, which is plentiful, to learn features.",
                "A linear classifier on good self-supervised features can approach a fully supervised network (on large image datasets).",
                "The same features can be reused for many tasks.",
            ],
            "how": [
                "For each example in a batch, make two random augmented views.",
                "Pass both through the encoder and a small projection head; normalise the vectors.",
                "Compute similarities between all pairs, divided by a temperature τ.",
                "Loss: for each view, cross-entropy for picking its partner among all other views (InfoNCE / NT-Xent).",
                "After training, drop the head and use the encoder's features for downstream tasks.",
            ],
            "visual": "ml-contrastive",
            "notice": "**Try this:** each colour is one example, shown as two views (circle and square) on a circle of embeddings. Training pulls partners together and pushes everything else away. With temperature 0.3 the loss falls to 0.981, partners end with similarity 1.000 and non-partners at −0.142 on average. Change τ and compare the readouts: a smaller τ makes the loss focus on the hardest negatives.",
            "io": ("Unlabelled examples and a set of random augmentations", "An encoder that turns each example into a feature vector; a small labelled set then trains a classifier on top"),
            "formula": "\\ell_i = -\\log \\frac{\\exp(\\text{sim}(z_i, z_{i'})/\\tau)}{\\sum_{k \\ne i} \\exp(\\text{sim}(z_i, z_k)/\\tau)}",
            "symbols": [("z_i, z_{i'}", "embeddings of the two views of the same example"), ("\\text{sim}", "cosine similarity"), ("\\tau", "temperature: smaller values focus on the hardest negatives"), ("k", "every other view in the batch")],
            "when": [
                "Lots of unlabelled data and few labels (images, audio, text, sensor data).",
                "You know which changes should not change the meaning (these become the augmentations).",
                "Not worth it for small tabular datasets: the gain is small, as in the example below.",
            ],
            "example": "On the 8×8 digits (code below), an encoder trained with the SimCLR loss on 1,257 unlabelled images, using hidden-pixel and noise augmentations, lowers the loss from 5.715 to 3.921 in 100 epochs. A logistic-regression probe on its features with only 40 labels scores 87.8% on the test set, versus 85.0% on raw pixels with the same 40 labels and 79.4% on the untrained encoder. The gain is small because 8×8 digits are already simple; on large image collections the gap between raw pixels and contrastive features is much bigger.",
            "pros": ["Learns from unlabelled data", "Features transfer to many tasks", "Strong results on images and audio at scale"],
            "cons": ["Needs good augmentations (domain knowledge)", "Needs many negatives (big batches or a queue)", "Training is expensive at real scale"],
            "mistakes": [
                "Augmentations that change the meaning (rotating a 6 into a 9), which teaches the wrong invariance.",
                "Evaluating the projection-head output instead of the encoder features.",
                "Judging the method on a tiny, already-easy dataset.",
            ],
            "code": '''import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype(np.float32)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
lab = np.random.default_rng(0).choice(len(y_tr), 40, replace=False)   # only 40 labels for the probe

def augment(xb):                       # a random "view": hide 30% of pixels, add noise
    return xb * (torch.rand_like(xb) > 0.3) + 0.2 * torch.randn_like(xb)

def nt_xent(z1, z2, tau=0.2):          # SimCLR loss: find your partner among 2n-1 others
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.T / tau
    sim.fill_diagonal_(-1e9)
    n = len(z1)
    partner = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)])
    return F.cross_entropy(sim, partner)

encoder = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 64))
head = nn.Sequential(nn.ReLU(), nn.Linear(64, 64))           # projection head, thrown away later
opt = torch.optim.Adam(list(encoder.parameters()) + list(head.parameters()), lr=1e-3)

def probe(features):                   # linear probe: logistic regression on 40 labels
    with torch.no_grad():
        f_tr, f_te = features(torch.tensor(X_tr)).numpy(), features(torch.tensor(X_te)).numpy()
    clf = LogisticRegression(C=100, max_iter=5000).fit(normalize(f_tr[lab]), y_tr[lab])
    return clf.score(normalize(f_te), y_te)

print("before training: probe accuracy", round(probe(encoder), 3))

# %%
data = torch.tensor(X_tr)              # all 1257 training images, labels NOT used
for epoch in range(1, 101):
    perm = torch.randperm(len(data))
    for i in range(0, len(data), 256):
        xb = data[perm[i:i + 256]]
        loss = nt_xent(head(encoder(augment(xb))), head(encoder(augment(xb))))
        opt.zero_grad(); loss.backward(); opt.step()
    if epoch in (1, 25, 100):
        print(f"epoch {epoch:3d}  contrastive loss {loss.item():.3f}  probe accuracy {probe(encoder):.3f}")

# %%
raw = LogisticRegression(C=100, max_iter=5000).fit(X_tr[lab], y_tr[lab]).score(X_te, y_te)
print("raw pixels, same 40 labels:      ", round(raw, 3))
print("contrastive features, 40 labels: ", round(probe(encoder), 3))''',
            "questions": [
                ("Why are negatives needed in contrastive learning?", "Without them, the network could map every input to the same vector: partners would match perfectly and nothing useful would be learned (collapse)."),
                ("What does the temperature τ do?", "It sharpens or flattens the softmax over similarities. A small τ focuses the loss on the hardest negatives (most similar non-partners)."),
                ("How does MoCo differ from SimCLR?", "MoCo keeps a queue of negatives from past batches, encoded by a momentum (slowly averaged) copy of the encoder, so it does not need huge batches."),
            ],
            "mcq": [
                ("A positive pair in contrastive learning is...", ["two examples of the same class", "two augmented views of the same example", "an example and its label", "two random examples"], 1, "No labels are used."),
                ("After contrastive pre-training, we usually...", ["keep the projection head for the classifier", "drop the head and train a small classifier on the encoder features", "delete the encoder", "retrain from scratch"], 1, "That is the linear probe."),
                ("Augmentations should...", ["change the meaning of the example", "keep the meaning but change the surface details", "always rotate by 180 degrees", "be the same for both views"], 1, "The network learns what stays the same."),
            ],
        },
        {
            "slug": "04_Masked_Modelling_BYOL_DINO",
            "title": "Masked Modelling, BYOL and DINO",
            "line": "learn by filling in what was hidden, or by matching a teacher",
            "time": 16,
            "meaning": "Two more families of self-supervised learning:\n\n- **Masked modelling:** hide part of the input and train the network to **fill it in**. BERT hides words in a sentence; masked autoencoders (MAE) hide most patches of an image. To fill gaps well, the network must learn how the parts of the input relate to each other.\n- **BYOL and DINO (self-distillation):** a **student** network sees one view and must predict the output of a **teacher** network that sees another view. The teacher is a slowly updated average of the student (an exponential moving average), and it gets no gradients. No negatives are needed. BYOL predicts the teacher's embedding; DINO matches the teacher's softmax over many prototype outputs, with centring and sharpening to avoid collapse.\n\n*Analogy for masking:* a fill-in-the-blanks exercise. You cannot fill in *The cat sat on the ___* without knowing something about cats and sentences.",
            "why": [
                "Masked modelling is how most large language models and many vision models are pre-trained.",
                "BYOL and DINO avoid needing many negatives, and DINO's features separate objects well without labels.",
                "All of them turn plentiful unlabelled data into useful features.",
            ],
            "how": [
                "Masked modelling: pick a random subset of the input to hide, run the network on the rest, compute the error only on the hidden parts, update.",
                "BYOL/DINO: make two views; the student encodes one, the teacher the other.",
                "The student is trained to match the teacher's output; the teacher is updated as a moving average of the student.",
                "Afterwards, use the encoder's features with a few labels (linear probe or fine-tuning).",
            ],
            "visual": "ml-masked-modelling",
            "notice": "**Try this:** a smooth signal with 40% of it hidden in one block. The model, trained on many similar signals, fills the gap with RMSE 0.096, while guessing the average signal gives 0.629. Raise the mask to 80%: too little is left to go on and the error rises to 0.445. Hiding a lot (but not everything) forces the model to learn the shape of the data.",
            "io": ("Unlabelled examples (text, images, signals)", "An encoder that has learned the structure of the data, plus (for masked modelling) a model that fills in missing parts"),
            "formula": "\\mathcal{L}_{\\text{mask}} = \\frac{1}{|M|}\\sum_{j \\in M} (\\hat{x}_j - x_j)^2, \\qquad \\theta_{\\text{teacher}} \\leftarrow m\\,\\theta_{\\text{teacher}} + (1-m)\\,\\theta_{\\text{student}}",
            "symbols": [("M", "the set of hidden positions"), ("\\hat{x}_j", "the model's fill-in for position j"), ("m", "teacher momentum, close to 1 (for example 0.996)"), ("\\theta", "network weights")],
            "when": [
                "Pre-training on large unlabelled collections of text, images, audio or sensor data.",
                "Masked modelling when the input has local structure (neighbouring words, patches, time steps).",
                "Not worth it for small tabular datasets, as the example below shows.",
            ],
            "example": "On the 8×8 digits (code below), a small network is trained to fill in a random half of the pixels of each image. After 150 epochs it fills hidden test pixels with RMSE 0.182, versus 0.270 for filling with the average pixel, so it has learned real structure. But a logistic-regression probe on its features, with 40 labels, scores 83.9%, slightly below raw pixels (85.0%). Learning to fill in does not automatically give better features for classification on a tiny dataset; at large scale (BERT, MAE, DINO) it does.",
            "pros": ["Learns from unlabelled data", "Masked modelling is simple and needs no negatives", "BYOL/DINO features transfer very well at scale"],
            "cons": ["Big gains appear only at large scale", "Collapse (everything mapping to one output) must be prevented in BYOL/DINO", "Choosing the mask ratio and shape matters"],
            "mistakes": [
                "Computing the reconstruction error on the visible parts too (it should focus on the hidden parts).",
                "Masking too little, which makes the task too easy to teach anything.",
                "Expecting a small model on a small dataset to beat simple features.",
            ],
            "code": '''import numpy as np, torch, torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype(np.float32)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
lab = np.random.default_rng(0).choice(len(y_tr), 40, replace=False)
MASK = 0.5                                           # hide half of the pixels

encoder = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU())
decoder = nn.Linear(64, 64)
opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=1e-3)
def encode(x, m):                                   # m = 1 where the pixel is hidden
    return encoder(torch.cat([x * (1 - m), m], dim=1))

data, test = torch.tensor(X_tr), torch.tensor(X_te)
mean_pixel = data.mean(0)
for epoch in range(1, 151):
    for i in range(0, len(data), 128):
        xb = data[torch.randperm(len(data))[:128]]
        m = (torch.rand_like(xb) < MASK).float()
        loss = (((decoder(encode(xb, m)) - xb) ** 2) * m).sum() / m.sum()   # error on hidden pixels only
        opt.zero_grad(); loss.backward(); opt.step()
    if epoch in (1, 50, 150):
        with torch.no_grad():
            g = torch.Generator().manual_seed(1)
            m = (torch.rand(test.shape, generator=g) < MASK).float()
            err = ((((decoder(encode(test, m)) - test) ** 2) * m).sum() / m.sum()).sqrt()
        print(f"epoch {epoch:3d}  fill-in RMSE on test digits {err:.3f}")
base = ((((mean_pixel - test) ** 2) * m).sum() / m.sum()).sqrt()
print(f"baseline (fill with the average pixel): {base:.3f}")

# %%
with torch.no_grad():
    z = lambda t: encode(t, torch.zeros_like(t)).numpy()   # features of the full image
    f_tr, f_te = z(data), z(test)
for name, a, b in [("raw pixels", X_tr, X_te), ("masked-model features", normalize(f_tr), normalize(f_te))]:
    clf = LogisticRegression(C=100, max_iter=5000).fit(a[lab], y_tr[lab])
    print(f"{name:22s} 40 labels -> test accuracy {clf.score(b, y_te):.3f}")''',
            "questions": [
                ("Why does masked modelling compute the loss only on hidden parts?", "The visible parts can simply be copied; the learning signal comes from predicting what the network could not see."),
                ("How do BYOL and DINO avoid collapse without negatives?", "The teacher is a slow moving average of the student and receives no gradient; BYOL adds a predictor on the student side, and DINO centres and sharpens the teacher's outputs."),
                ("Why does MAE hide as much as 75% of an image?", "Images are very redundant; hiding a little can be solved by copying neighbouring pixels, so a high ratio forces the model to understand the content."),
            ],
            "mcq": [
                ("BERT is pre-trained by...", ["predicting hidden words", "contrasting pairs of sentences only", "reinforcement learning", "clustering"], 0, "It is masked language modelling."),
                ("In BYOL and DINO the teacher is...", ["a bigger pre-trained model", "a moving average of the student", "a human annotator", "a random network that never changes"], 1, "It is updated by momentum, not gradients."),
                ("The masked-modelling loss is computed on...", ["all pixels equally", "only the hidden positions", "only the labels", "the teacher's weights"], 1, "Visible parts can just be copied."),
            ],
        },
    ],
}
