"""Chapter 04: Unsupervised learning."""

CHAPTER = {
    "folder": "04_Unsupervised_Learning",
    "title": "04 - Unsupervised Learning",
    "intro": "Finding structure in data without labels: clustering (k-means, hierarchical, DBSCAN, Gaussian mixtures), dimensionality reduction (PCA, t-SNE, UMAP), anomaly detection and association rules.",
    "lessons": [
        {
            "slug": "01_K_Means",
            "title": "K-Means Clustering",
            "line": "assign points to the nearest centre, move the centres, repeat",
            "time": 15,
            "meaning": "**Clustering** groups similar examples together when there are **no labels**. **k-means** finds **k** groups. Each group has a **centre** (centroid). The algorithm repeats two steps: give every point to its nearest centre, then move each centre to the average of its points. It stops when nothing changes.\n\n*Analogy:* placing k ice-cream stalls on a beach. Each person walks to the nearest stall; then each stall moves to the middle of its customers; repeat.",
            "why": [
                "Simple, fast and scales to millions of points.",
                "Useful for customer segments, compressing colours in images, and grouping documents.",
                "Its centres are easy to describe (\"the average customer of group 2\").",
            ],
            "how": [
                "Choose k and place k starting centres (k-means++ spreads them out).",
                "**Assign:** each point joins its nearest centre.",
                "**Update:** move each centre to the mean of its points.",
                "Repeat until assignments stop changing.",
                "Run several random starts and keep the one with the lowest **inertia**.",
            ],
            "visual": "ml-kmeans",
            "notice": "**Try this:** watch the two steps alternate: thin lines show which centre each point belongs to, then the centres slide to the middle of their points, and the inertia curve drops. Change *random start*: some starts get stuck with two centres sharing one group (higher inertia). The elbow chart shows the best inertia for each k; the bend is at k = 4.",
            "io": ("Unlabelled points (features only) and a number k", "A cluster number for each point, and k centres"),
            "formula": "\\text{inertia} = \\sum_{i=1}^{n} \\lVert x_i - \\mu_{c(i)} \\rVert^2, \\qquad \\mu_j = \\frac{1}{|C_j|}\\sum_{x_i \\in C_j} x_i",
            "symbols": [("\\mu_j", "centre of cluster j"), ("c(i)", "the cluster point i is assigned to"), ("C_j", "the set of points in cluster j")],
            "when": [
                "Roughly round, similar-sized groups.",
                "Large datasets where speed matters.",
                "Not for odd shapes (moons, rings), very different densities, or lots of outliers: use DBSCAN or a mixture model.",
            ],
            "example": "A shop groups customers by yearly spend and visits per month. k-means with k = 4 finds bargain hunters, occasional big spenders, loyal regulars and new customers; marketing then writes one message per group.",
            "pros": ["Fast and simple", "Scales to big data", "Centres are easy to interpret"],
            "cons": ["You must choose k", "Assumes round clusters of similar size", "Sensitive to scale, outliers and the starting centres"],
            "mistakes": [
                "Not scaling features, so one large-range feature decides everything.",
                "Using a single random start.",
                "Choosing k only by inertia: it always falls as k grows. Use the elbow or the silhouette score.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

X, true_groups = make_blobs(n_samples=400, centers=4, cluster_std=1.0, random_state=7)

for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    print(f"k = {k}  inertia {km.inertia_:8.1f}  silhouette {silhouette_score(X, km.labels_):.3f}")

# %%
km = KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
print("centres:\\n", km.cluster_centers_.round(2))
print("points per cluster:", np.bincount(km.labels_))
print("cluster of a new point (0, 0):", km.predict([[0, 0]])[0])

# %%
# Single random starts can get stuck; several restarts (n_init) protect you
single = [KMeans(n_clusters=4, n_init=1, init="random", random_state=s).fit(X).inertia_ for s in range(8)]
print("inertia of 8 single random starts:", [round(v) for v in single])
print("best of 10 starts (n_init=10):    ", round(km.inertia_))''',
            "questions": [
                ("How do you choose k?", "Try several values and look for the elbow in the inertia curve, compare silhouette scores, or use domain knowledge (for example, the business wants 5 segments)."),
                ("Why does k-means need feature scaling?", "It uses Euclidean distance, so a feature with a large numeric range dominates the distance and therefore the clusters."),
                ("Does k-means always find the best clustering?", "No. It always converges, but only to a local minimum that depends on the starting centres. k-means++ initialisation and several restarts (n_init) reduce the risk."),
            ],
            "mcq": [
                ("In the update step, each centre moves to...", ["a random point", "the mean of its assigned points", "the origin", "the farthest point"], 1, "That minimises the squared distances within the cluster."),
                ("Inertia always gets smaller when...", ["k grows", "k shrinks", "data is scaled", "outliers are added"], 0, "More centres can only bring points closer; that is why inertia alone cannot choose k."),
                ("k-means struggles most with...", ["round clusters", "two interleaved moon shapes", "well-separated blobs", "scaled data"], 1, "It assumes compact, roughly round groups."),
            ],
        },
        {
            "slug": "02_Hierarchical_Clustering",
            "title": "Hierarchical Clustering",
            "line": "merge the closest groups step by step and read the dendrogram",
            "time": 14,
            "meaning": "**Agglomerative hierarchical clustering** starts with every point as its own cluster and repeatedly **merges the two closest clusters** until only one is left. The history of merges is drawn as a tree called a **dendrogram**. Cutting the dendrogram at some height gives any number of clusters you like, without re-running anything.",
            "why": [
                "You do not have to choose the number of clusters in advance.",
                "The dendrogram shows structure at every scale: groups inside groups.",
                "Works with any distance measure, including custom ones.",
            ],
            "how": [
                "Compute the distance between every pair of points.",
                "Merge the closest pair of clusters.",
                "Update the distances using a **linkage** rule: single (closest members), complete (farthest members), average, or Ward (smallest increase in variance).",
                "Repeat until one cluster remains, recording the height of each merge.",
                "Cut the dendrogram where there is a big vertical gap.",
            ],
            "visual": "ml-hierarchical",
            "notice": "**Try this:** watch merges appear as joints in the dendrogram, each at the height of the merge distance. Switch *linkage* to single and see long, chain-like merges. In the last phase, change *clusters after the cut* and watch the red line move and the colours change.",
            "io": ("Unlabelled points, a distance, a linkage rule", "A dendrogram, and cluster labels for any cut"),
            "formula": "d_{\\text{single}}(A,B) = \\min_{a\\in A, b\\in B} d(a,b), \\quad d_{\\text{complete}}(A,B) = \\max_{a,b} d(a,b), \\quad d_{\\text{average}}(A,B) = \\frac{1}{|A||B|}\\sum_{a,b} d(a,b)",
            "symbols": [("A, B", "two clusters"), ("d(a,b)", "distance between two points")],
            "when": [
                "Small to medium datasets (it needs all pairwise distances, so roughly n² memory).",
                "When the hierarchy itself is interesting: species, documents, gene expression.",
                "Not for hundreds of thousands of points.",
            ],
            "example": "Biologists cluster animals by DNA similarity; the dendrogram becomes a family tree, and cutting it at different heights gives species, genera and families.",
            "pros": ["No need to fix k first", "Dendrogram is very informative", "Any distance or linkage"],
            "cons": ["Slow and memory-hungry for big n", "Merges can never be undone", "Single linkage can chain unrelated points together"],
            "mistakes": [
                "Running it on 100,000 points.",
                "Not scaling features.",
                "Using Ward linkage with a non-Euclidean distance.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from scipy.cluster.hierarchy import linkage, fcluster

X, species = load_iris(return_X_y=True)
Xs = StandardScaler().fit_transform(X)

for link in ["single", "complete", "average", "ward"]:
    labels = AgglomerativeClustering(n_clusters=3, linkage=link).fit_predict(Xs)
    print(f"{link:8} cluster sizes {np.bincount(labels)}  agreement with species (ARI) {adjusted_rand_score(species, labels):.3f}")

# %%
# The merge history (dendrogram data) and cutting it at different heights
Z = linkage(Xs, method="ward")
print("last three merges (cluster a, cluster b, height, size):\\n", Z[-3:].round(2))
for k in [2, 3, 4]:
    print(f"cut into {k} clusters -> sizes {np.bincount(fcluster(Z, k, criterion='maxclust'))[1:]}")''',
            "questions": [
                ("What does the height of a joint in a dendrogram mean?", "The distance between the two clusters at the moment they were merged. Long vertical lines mean well-separated groups."),
                ("Compare single and complete linkage.", "Single linkage uses the closest pair of points, so it can follow chains and find elongated shapes but is sensitive to noise. Complete linkage uses the farthest pair, giving compact, similar-sized clusters."),
                ("Why is hierarchical clustering slow on big data?", "It needs the distance between all pairs of points (n² of them) and repeated merges, so time and memory grow at least quadratically."),
            ],
            "mcq": [
                ("Agglomerative clustering starts with...", ["one big cluster", "each point as its own cluster", "k random centres", "a labelled training set"], 1, "It merges bottom-up."),
                ("To get 3 clusters from a dendrogram you...", ["re-run with k = 3", "cut it where 3 branches cross the line", "delete leaves", "average the heights"], 1, "One tree gives every possible number of clusters."),
                ("Which linkage minimises the increase in within-cluster variance?", ["single", "complete", "average", "Ward"], 3, "Ward merges the pair that increases variance the least."),
            ],
        },
        {
            "slug": "03_DBSCAN",
            "title": "DBSCAN",
            "line": "density-based clustering that finds any shape and marks noise",
            "time": 14,
            "meaning": "**DBSCAN** (density-based spatial clustering of applications with noise) says: a cluster is a region where points are **packed closely together**. A point with at least **minPts** neighbours within a radius **eps** is a **core point**. Clusters grow outward from core points. Points in sparse areas that no cluster reaches are labelled **noise**.",
            "why": [
                "Finds clusters of any shape (moons, rings, snakes).",
                "Does not need the number of clusters.",
                "Labels outliers as noise instead of forcing them into a group.",
            ],
            "how": [
                "For every point, count the neighbours within distance eps.",
                "Points with at least minPts neighbours are **core** points.",
                "Start from an unvisited core point and add every point within eps; keep spreading from any new core points.",
                "Non-core points reached this way are **border** points.",
                "Points never reached are **noise**.",
            ],
            "visual": "ml-dbscan",
            "notice": "**Try this:** with the default settings DBSCAN finds the two moons and leaves the scattered points as noise (red crosses). Lower *eps* to 0.040: the moons break into many small clusters and noise explodes. Raise it to 0.150: everything becomes one cluster.",
            "io": ("Unlabelled points, eps and minPts", "A cluster label for each point, or −1 for noise"),
            "formula": "N_\\varepsilon(p) = \\{q : d(p,q) \\le \\varepsilon\\}, \\qquad p \\text{ is core} \\iff |N_\\varepsilon(p)| \\ge \\text{minPts}",
            "symbols": [("\\varepsilon", "eps: the neighbourhood radius"), ("N_\\varepsilon(p)", "the points within eps of p (including p)"), ("\\text{minPts}", "neighbours needed to be a core point")],
            "when": [
                "Irregular shapes and noisy data (GPS points, sensor readings).",
                "When you do not know how many clusters there are.",
                "Not when clusters have very different densities (one eps cannot fit all); try HDBSCAN then.",
            ],
            "example": "A delivery company runs DBSCAN on GPS stop locations. Dense groups become customer areas of any shape, and isolated stops are flagged as noise for checking.",
            "pros": ["Any cluster shape", "Finds noise and outliers", "No k to choose"],
            "cons": ["Sensitive to eps and minPts", "Struggles with varying densities", "Distances lose meaning in very high dimensions"],
            "mistakes": [
                "Not scaling features before choosing eps.",
                "Guessing eps; use a k-distance plot (sorted distance to the k-th neighbour) and pick the elbow.",
                "Treating noise points as a real cluster.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

X, truth = make_moons(400, noise=0.07, random_state=0)
rng = np.random.default_rng(0)
X = np.vstack([X, rng.uniform([-1.5, -1], [2.5, 1.5], (20, 2))])
truth = np.append(truth, [-1] * 20)

km = KMeans(2, n_init=10, random_state=0).fit_predict(X)
print("k-means agreement with the moons (ARI):", round(adjusted_rand_score(truth, km), 3))

for eps in [0.05, 0.15, 0.5]:
    lab = DBSCAN(eps=eps, min_samples=5).fit_predict(X)
    print(f"DBSCAN eps={eps:<4}  clusters {len(set(lab) - {-1})}  noise {np.sum(lab == -1):3d}  ARI {adjusted_rand_score(truth, lab):.3f}")

# %%
# Choosing eps: distance to the 5th nearest neighbour, sorted
d = np.sort(NearestNeighbors(n_neighbors=5).fit(X).kneighbors(X)[0][:, -1])
print("5th-neighbour distance at the 50th, 90th, 95th, 99th percentile:", np.percentile(d, [50, 90, 95, 99]).round(3))''',
            "questions": [
                ("What are core, border and noise points?", "A core point has at least minPts points within eps. A border point is within eps of a core point but is not core itself. Noise points are neither."),
                ("How do you choose eps?", "Plot each point's distance to its k-th nearest neighbour (k = minPts), sorted; pick eps at the elbow where distances shoot up."),
                ("When does DBSCAN fail?", "When clusters have very different densities, since one eps cannot suit all of them, and in high dimensions where distances become similar."),
            ],
            "mcq": [
                ("DBSCAN needs you to choose...", ["k", "eps and minPts", "the number of trees", "a learning rate"], 1, "It never asks for the number of clusters."),
                ("A point far from all others is labelled...", ["a core point", "a border point", "noise", "a centroid"], 2, "No cluster reaches it."),
                ("Compared with k-means, DBSCAN is better at...", ["round clusters only", "arbitrary shapes and noise", "very high dimensions", "huge k"], 1, "Density-based clusters can bend."),
            ],
        },
        {
            "slug": "04_Gaussian_Mixture_Models",
            "title": "Gaussian Mixture Models",
            "line": "soft clusters shaped like ellipses, fitted with the EM algorithm",
            "time": 16,
            "meaning": "A **Gaussian mixture model (GMM)** assumes the data comes from a few **bell-shaped blobs** (Gaussians), each with its own centre, shape and size, mixed together. It fits them with the **EM algorithm** and gives each point a **probability** of belonging to each blob (a *soft* assignment), unlike k-means, which gives a hard yes/no.",
            "why": [
                "Clusters can be stretched and tilted (ellipses), not just round.",
                "Soft memberships show uncertainty for points between groups.",
                "It is a full probability model: it can score how unusual a new point is and even generate new data.",
            ],
            "how": [
                "Start with K blobs (centres, covariance shapes and weights), often from k-means.",
                "**E-step:** for every point, compute the probability that each blob produced it.",
                "**M-step:** update each blob's centre, shape and weight using those probabilities as weights.",
                "Repeat until the **log-likelihood** stops improving.",
                "Choose K with BIC or AIC (lower is better).",
            ],
            "visual": "ml-gmm",
            "notice": "**Try this:** watch the ellipses start as small circles and stretch to fit the three tilted groups while the log-likelihood rises and then flattens. Hover a point between two groups to read its soft membership. Change *number of components* to 2 or 4 and see how EM shares the data.",
            "io": ("Unlabelled points and the number of components K", "K Gaussians (means, covariances, weights) and a membership probability for every point"),
            "formula": "p(x) = \\sum_{k=1}^{K} \\pi_k\\, \\mathcal N(x \\mid \\mu_k, \\Sigma_k), \\qquad \\gamma_{ik} = \\frac{\\pi_k \\mathcal N(x_i\\mid \\mu_k,\\Sigma_k)}{\\sum_j \\pi_j \\mathcal N(x_i\\mid\\mu_j,\\Sigma_j)}",
            "symbols": [("\\pi_k", "weight of component k (how common it is)"), ("\\mu_k, \\Sigma_k", "centre and covariance (shape) of component k"), ("\\gamma_{ik}", "responsibility: probability that point i belongs to component k")],
            "when": [
                "Elliptical or overlapping clusters.",
                "When you need probabilities or a density (for anomaly scores).",
                "Not for strange non-elliptical shapes, or very high dimensions with little data (covariances become unstable).",
            ],
            "example": "In speaker recognition, each person's voice features were classically modelled as a mixture of Gaussians; a new recording is assigned to the speaker whose mixture gives it the highest likelihood.",
            "pros": ["Soft, probabilistic clusters", "Flexible elliptical shapes", "Gives a density for anomaly detection"],
            "cons": ["Must choose K", "EM can get stuck in poor local optima", "Covariance estimates need enough data"],
            "mistakes": [
                "Using full covariance with very little data (try 'diag' or 'spherical').",
                "Running EM only once; use several initialisations.",
                "Reading soft memberships as certainty about the real-world groups.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

X, truth = make_blobs(600, centers=3, random_state=170)
X = X @ np.array([[0.6, -0.64], [-0.4, 0.85]])      # stretch and tilt the blobs

km = KMeans(3, n_init=10, random_state=0).fit_predict(X)
gmm = GaussianMixture(3, covariance_type="full", random_state=0).fit(X)
print("k-means ARI:", round(adjusted_rand_score(truth, km), 3), "  GMM ARI:", round(adjusted_rand_score(truth, gmm.predict(X)), 3))
print("EM iterations:", gmm.n_iter_, " weights:", gmm.weights_.round(2))

# %%
# Soft memberships for three points
print("membership probabilities:\\n", gmm.predict_proba(X[:3]).round(3))

# %%
# Choosing K with BIC (lower is better)
for k in range(1, 6):
    print(f"K = {k}  BIC {GaussianMixture(k, random_state=0).fit(X).bic(X):8.1f}")''',
            "questions": [
                ("How is a GMM different from k-means?", "k-means gives hard assignments and assumes round clusters of similar size. A GMM gives soft probabilities and lets each cluster have its own elliptical shape, size and weight. k-means is like a GMM with equal, round covariances and hard assignments."),
                ("What do the E-step and M-step do?", "The E-step computes each point's responsibility for each component given the current parameters. The M-step re-estimates the parameters using those responsibilities as weights."),
                ("How do you choose the number of components?", "Fit several K and compare an information criterion such as BIC, which rewards fit but penalises extra parameters."),
            ],
            "mcq": [
                ("A GMM gives each point...", ["one hard label only", "a probability for each component", "a distance to the origin", "a decision tree path"], 1, "That is a soft assignment."),
                ("EM guarantees that the log-likelihood...", ["reaches the global maximum", "never decreases between iterations", "is always zero", "decreases"], 1, "It only guarantees steady improvement to a local optimum."),
                ("The covariance matrix controls a component's...", ["weight", "shape and orientation", "number of points", "learning rate"], 1, "It stretches and tilts the ellipse."),
            ],
        },
        {
            "slug": "05_PCA",
            "title": "Principal Component Analysis (PCA)",
            "line": "rotate the data to the directions of largest spread and keep the important ones",
            "time": 16,
            "background": "[Phase 0 Mathematics](../../../00_Mathematics/README.md) (vectors and matrices)",
            "meaning": "**Dimensionality reduction** means describing each example with fewer numbers while keeping as much information as possible. **PCA** finds new axes, called **principal components**, that point in the directions where the data **spreads out the most**. The first component holds the most variance, the second the most of what is left (at a right angle to the first), and so on. Keeping only the first few components gives a smaller, still-informative version of the data.",
            "why": [
                "Speeds up models and removes redundant, correlated features.",
                "Lets you plot high-dimensional data in 2-D.",
                "Reduces noise and helps with the curse of dimensionality.",
            ],
            "how": [
                "**Centre** the data (subtract each feature's mean); usually also scale it.",
                "Compute the **covariance matrix** of the features.",
                "Find its **eigenvectors** (the component directions) and **eigenvalues** (the variance along each).",
                "Sort by eigenvalue and keep the top k components.",
                "Project the data onto them: each example becomes k numbers.",
            ],
            "visual": "ml-pca",
            "notice": "**Try this:** watch the line spin and the variance meter rise and fall; the dot on the right-hand curve peaks exactly at PC1. Then the points slide onto PC1: two numbers become one. Lower *correlation between the features* to 0: no direction is special and PC1 keeps only about half the spread.",
            "io": ("A table with d numeric features", "k ≪ d new features (component scores) and the share of variance each keeps"),
            "formula": "\\Sigma = \\frac{1}{n} X_c^\\top X_c, \\qquad \\Sigma v_j = \\lambda_j v_j, \\qquad Z = X_c\\,[v_1, \\dots, v_k], \\qquad \\text{explained}_j = \\frac{\\lambda_j}{\\sum_i \\lambda_i}",
            "symbols": [("X_c", "centred data"), ("\\Sigma", "covariance matrix"), ("v_j, \\lambda_j", "j-th eigenvector (direction) and eigenvalue (variance)"), ("Z", "the reduced data")],
            "when": [
                "Many correlated numeric features.",
                "Visualising data, or speeding up a slow model.",
                "Not when the important structure is curved (use t-SNE or UMAP to visualise), or when you must keep original, interpretable features.",
            ],
            "example": "The handwritten digits dataset has 64 pixel features. PCA keeps 90% of the variance with about 21 components, and a classifier on those 21 numbers is almost as accurate as on all 64.",
            "pros": ["Fast and exact", "Removes correlation", "Explained variance tells you what you lose"],
            "cons": ["Only linear directions", "Components are mixtures of features, harder to explain", "Sensitive to feature scaling"],
            "mistakes": [
                "Forgetting to scale features with different units.",
                "Fitting PCA on all data before the train/test split (leakage).",
                "Assuming the highest-variance direction is the most useful for prediction; it may not be.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X, y = load_digits(return_X_y=True)
pca = PCA().fit(X)
cum = np.cumsum(pca.explained_variance_ratio_)
print("features:", X.shape[1])
for p in [0.5, 0.8, 0.9, 0.95]:
    print(f"components needed for {p:.0%} of the variance: {np.argmax(cum >= p) + 1}")

# %%
# PCA by hand: eigenvectors of the covariance matrix
Xc = X - X.mean(axis=0)
vals, vecs = np.linalg.eigh(np.cov(Xc, rowvar=False))
print("top 3 eigenvalues by hand:", np.sort(vals)[::-1][:3].round(1))
print("top 3 from sklearn:       ", pca.explained_variance_[:3].round(1))

# %%
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
for k in [5, 21, 64]:
    m = make_pipeline(StandardScaler(), PCA(k), LogisticRegression(max_iter=3000)).fit(X_tr, y_tr)
    print(f"logistic regression on {k:2d} components: test accuracy {m.score(X_te, y_te):.3f}")''',
            "questions": [
                ("What does the first principal component represent?", "The direction in feature space along which the data varies the most; projecting onto it keeps the largest possible share of the total variance."),
                ("Why scale features before PCA?", "PCA follows variance. A feature measured in large units has a large variance and would dominate the components purely because of its units."),
                ("How do you choose the number of components?", "Keep enough to explain a target share of variance (for example 90% or 95%), look for an elbow in the scree plot, or choose by validation score of the downstream model."),
            ],
            "mcq": [
                ("Principal components are...", ["the original features", "eigenvectors of the covariance matrix", "cluster centres", "decision boundaries"], 1, "Their eigenvalues are the variances along them."),
                ("PC2 is always ... to PC1.", ["parallel", "at a right angle (orthogonal)", "identical", "opposite"], 1, "Components are orthogonal."),
                ("PCA can find...", ["only straight-line (linear) structure", "any curved structure", "class labels", "missing values"], 0, "It is a linear method."),
            ],
        },
        {
            "slug": "06_tSNE_and_UMAP",
            "title": "t-SNE and UMAP",
            "line": "non-linear maps that keep neighbours together",
            "time": 15,
            "background": "[PCA](../05_PCA/README.md)",
            "meaning": "**t-SNE** (t-distributed stochastic neighbour embedding) and **UMAP** (uniform manifold approximation and projection) turn high-dimensional data into a 2-D or 3-D **map** for looking at. Their goal is different from PCA: they try to keep **neighbours next to neighbours**, even if the overall shape gets bent. Similar examples end up in tight islands, which makes hidden groups easy to see.",
            "why": [
                "PCA's flat projection can hide groups that live on curved surfaces.",
                "They give the most readable pictures of complex data: images, text embeddings, single cells.",
                "A quick way to check if your features separate the classes at all.",
            ],
            "how": [
                "In the original space, compute for each point which others are its neighbours, as probabilities P (perplexity sets how many neighbours count).",
                "Place the points randomly in 2-D.",
                "Compute the same neighbour probabilities Q in 2-D, using a heavy-tailed (Student t) curve.",
                "Move the points to make Q match P (minimise the KL divergence): neighbours pull together, others push apart.",
                "UMAP does something similar with a fuzzy neighbour graph and is much faster on large data.",
            ],
            "visual": "ml-tsne",
            "notice": "**Try this:** on the left, the straight PCA view; on the right, t-SNE starting from a tiny random cloud. Watch the islands form while the KL divergence falls. Change the *perplexity* (3 vs 30): the same data gives a different-looking map. Island positions and sizes are not meaningful; only who is next to whom is.",
            "io": ("High-dimensional points", "2-D (or 3-D) coordinates for plotting"),
            "formula": "p_{j\\mid i} \\propto e^{-\\lVert x_i - x_j\\rVert^2 / 2\\sigma_i^2}, \\qquad q_{ij} \\propto \\big(1 + \\lVert y_i - y_j\\rVert^2\\big)^{-1}, \\qquad \\text{KL}(P\\,\\|\\,Q) = \\sum_{i\\ne j} p_{ij}\\log\\frac{p_{ij}}{q_{ij}}",
            "symbols": [("x_i", "point i in the original space"), ("y_i", "point i on the 2-D map"), ("\\sigma_i", "neighbourhood width, set by the perplexity"), ("p_{ij}, q_{ij}", "neighbour probabilities in the original space and on the map")],
            "when": [
                "Visual exploration of embeddings, images or gene data.",
                "Not as input features for a model, and not to measure distances between clusters.",
                "Use UMAP (`pip install umap-learn`) when you have hundreds of thousands of points.",
            ],
            "example": "Running t-SNE on the 64-pixel handwritten digits shows ten clear islands, one per digit, even though the algorithm never sees the labels. Some 1s and 7s sit close together because they really do look alike.",
            "pros": ["Reveals clusters PCA misses", "Beautiful, readable maps", "UMAP is fast and keeps more global shape"],
            "cons": ["Distances between islands and island sizes are not meaningful", "Results change with perplexity and random seed", "t-SNE is slow on very large data and cannot map new points easily"],
            "mistakes": [
                "Reading cluster sizes or gaps as real quantities.",
                "Running it once and trusting one picture; try several perplexities and seeds.",
                "Using the 2-D coordinates as features for a classifier.",
            ],
            "code": '''import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

X, y = load_digits(return_X_y=True)
X_pca = PCA(2, random_state=0).fit_transform(X)
X_tsne = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X)

# How well do the 2-D maps keep similar digits together?
# (k-NN accuracy on the 2-D coordinates; labels were NOT used to make the maps)
for name, Z in [("PCA", X_pca), ("t-SNE", X_tsne)]:
    acc = cross_val_score(KNeighborsClassifier(5), Z, y, cv=5).mean()
    print(f"{name:6} 2-D map: same-digit neighbours (5-NN accuracy) {acc:.3f}")

# %%
# Different perplexities give different maps of the same data
for perp in [5, 50]:
    Z = TSNE(2, perplexity=perp, init="pca", random_state=0).fit_transform(X)
    print(f"perplexity {perp:2d}: map spans x {np.ptp(Z[:, 0]):.0f}, y {np.ptp(Z[:, 1]):.0f}")''',
            "questions": [
                ("Why shouldn't you interpret distances between t-SNE clusters?", "t-SNE only tries to preserve local neighbourhoods. The heavy-tailed map distribution pushes groups apart by arbitrary amounts, so gaps and cluster sizes do not reflect real distances or densities."),
                ("What does perplexity control?", "Roughly the number of effective neighbours each point considers. Low values focus on very local structure; high values consider broader structure."),
                ("When would you choose UMAP over t-SNE?", "For large datasets (it is much faster), when you want to embed new points later, or when you want a bit more of the global layout preserved."),
            ],
            "mcq": [
                ("t-SNE mainly preserves...", ["global distances", "local neighbourhoods", "the class labels", "feature scales"], 1, "Neighbours stay neighbours."),
                ("Is t-SNE a good way to create features for a classifier?", ["yes, always", "no, it is mainly for visualisation", "only with labels", "only for text"], 1, "Its coordinates are unstable and it cannot map new points directly."),
                ("Compared with PCA, t-SNE is...", ["linear", "non-linear", "exactly the same", "supervised"], 1, "It can unfold curved structure."),
            ],
        },
        {
            "slug": "07_Anomaly_Detection",
            "title": "Anomaly Detection with Isolation Forest",
            "line": "outliers are few and different, so they are easy to cut off",
            "time": 14,
            "meaning": "**Anomaly detection** finds rare examples that do not look like the rest: fraud, faulty machines, intrusions. An **isolation forest** uses a simple idea: if you keep cutting the data with **random** lines, an unusual point gets **isolated after very few cuts**, while a normal point inside a crowd needs many. Short average path length means anomaly.",
            "why": [
                "Labels for rare events are scarce; anomaly detection works without them.",
                "Isolation forest is fast, handles many features and needs no distance calculations.",
                "Gives a score you can rank and threshold.",
            ],
            "how": [
                "Take a random sample of the data (for example 256 rows).",
                "Build an isolation tree: pick a random feature and a random cut between its min and max; repeat in each part until points are alone or a depth limit is hit.",
                "Build many such trees.",
                "For each point, average the number of cuts needed to isolate it (the **path length**).",
                "Turn it into a score; points above a threshold (or the top few %) are anomalies.",
            ],
            "visual": "ml-isolation-forest",
            "notice": "**Try this:** compare the two panels: the outlier is boxed in after only 3 random cuts, the normal point needs 12. In the score map, red areas get high scores. Move the *anomaly score threshold* down to 0.45 and many ordinary points get flagged; up to 0.75 and only the most extreme remain.",
            "io": ("Unlabelled rows (usually mostly normal)", "An anomaly score per row, and a flag above a threshold"),
            "formula": "s(x) = 2^{-\\,E[h(x)]\\,/\\,c(n)}, \\qquad c(n) = 2H(n-1) - \\frac{2(n-1)}{n}",
            "symbols": [("h(x)", "path length: number of cuts needed to isolate x in one tree"), ("E[h(x)]", "its average over all trees"), ("c(n)", "average path length for n points, used to normalise"), ("H(i)", "harmonic number, about ln(i) + 0.577")],
            "when": [
                "Fraud, defects and intrusion detection with few or no labels.",
                "Many features, large data.",
                "If you have enough labelled anomalies, a supervised classifier usually works better.",
            ],
            "example": "A bank scores every card transaction with an isolation forest trained on normal behaviour. The 0.1% with the highest scores are sent for review, catching unusual amounts at unusual times and places.",
            "pros": ["Fast, scales to big data", "No distance or density estimates needed", "Few settings"],
            "cons": ["Needs a threshold or contamination guess", "Axis-parallel cuts can miss some anomaly shapes", "Scores are relative, not probabilities"],
            "mistakes": [
                "Setting `contamination` far from the true anomaly rate.",
                "Evaluating with accuracy: with 1% anomalies, flagging nothing is 99% accurate. Use precision and recall.",
                "Including obvious ID or time-stamp columns that make every row unique.",
            ],
            "code": '''import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score

rng = np.random.default_rng(0)
normal = rng.normal(0, 1, (1000, 2))
anomalies = rng.uniform(-6, 6, (20, 2))
anomalies = anomalies[np.abs(anomalies).max(axis=1) > 3.5]
X = np.vstack([normal, anomalies])
truth = np.r_[np.zeros(len(normal)), np.ones(len(anomalies))]
print("rows:", len(X), " true anomalies:", len(anomalies))

iso = IsolationForest(n_estimators=200, contamination=0.015, random_state=0).fit(X)
flag = (iso.predict(X) == -1).astype(int)
print("flagged:", flag.sum(), " precision:", round(precision_score(truth, flag), 3), " recall:", round(recall_score(truth, flag), 3))

# %%
# score_samples: lower = more anomalous (sklearn flips the sign of the paper's score)
s = iso.score_samples([[0, 0], [2.5, 0], [5, 5]])
print("scores for a central point, an edge point and a far point:", s.round(3))''',
            "questions": [
                ("Why are anomalies isolated with fewer random cuts?", "They are few and sit in sparse regions far from other points, so a random cut is likely to separate them early. Normal points are surrounded by many others and need many cuts."),
                ("How do you evaluate an anomaly detector?", "With labelled examples if you have some: precision, recall, PR-AUC, or precision at the top k flagged. Accuracy is misleading because anomalies are rare."),
                ("What does the contamination parameter do?", "It sets the threshold so that roughly that fraction of the training data is flagged; it does not change the scores themselves."),
            ],
            "mcq": [
                ("In an isolation forest, an anomaly has a ... path length.", ["long", "short", "zero", "random"], 1, "It is isolated quickly."),
                ("Isolation trees choose split thresholds...", ["by Gini impurity", "at random", "at the median", "with gradient descent"], 1, "Randomness is the whole idea."),
                ("With 1% anomalies, a model that flags nothing has accuracy...", ["1%", "50%", "99%", "0%"], 2, "Which is why accuracy is useless here."),
            ],
        },
        {
            "slug": "08_Association_Rules",
            "title": "Association Rules (Apriori)",
            "line": "\"people who buy bread and butter also buy jam\": support, confidence and lift",
            "time": 14,
            "meaning": "**Association rule mining** finds items that often appear **together** in transactions, and turns them into rules like **{bread, butter} → {jam}**. Three numbers judge a rule: **support** (how often the items appear together), **confidence** (how often the rule is right when its left side appears) and **lift** (how much more likely the right side is because of the left side). The **Apriori** algorithm finds frequent item sets efficiently.",
            "why": [
                "Market-basket analysis: shelf placement, bundles and recommendations.",
                "Finds co-occurrence patterns in any set-like data (symptoms, web pages visited, software packages).",
                "Results are human-readable rules.",
            ],
            "how": [
                "Count how often each single item appears; keep items above a **minimum support**.",
                "Build candidate pairs only from frequent items (the **Apriori property**: every subset of a frequent set must be frequent).",
                "Count the pairs; keep the frequent ones. Repeat for triples, and so on.",
                "From each frequent set, form rules A → B and keep those above a **minimum confidence**.",
                "Rank rules by lift (above 1 means a real positive association).",
            ],
            "visual": "ml-apriori",
            "notice": "**Try this:** watch the highlighted baskets as each candidate is counted. Raise *minimum support* to 6: half the items drop out and only one pair survives. In the *Rules* phase, compare confidence and lift: a rule can have high confidence just because its right side is common; lift corrects for that.",
            "io": ("A list of transactions (sets of items)", "Frequent item sets and rules with support, confidence and lift"),
            "formula": "\\text{support}(A) = \\frac{\\#\\{\\text{baskets} \\supseteq A\\}}{N}, \\quad \\text{conf}(A\\to B) = \\frac{\\text{support}(A\\cup B)}{\\text{support}(A)}, \\quad \\text{lift}(A \\to B) = \\frac{\\text{conf}(A\\to B)}{\\text{support}(B)}",
            "symbols": [("N", "number of transactions"), ("A, B", "item sets: the rule's left and right side")],
            "when": [
                "Transaction data: shopping baskets, clicks, prescriptions.",
                "When you want readable rules rather than a black-box recommender.",
                "Not for numeric prediction; and with thousands of items use FP-Growth or a recommender model.",
            ],
            "example": "A supermarket finds {nappies} → {baby wipes} with confidence 0.6 and lift 3. It places the two products near each other and offers a bundle discount.",
            "pros": ["Readable rules", "No labels needed", "Apriori pruning avoids counting hopeless sets"],
            "cons": ["Can produce huge numbers of rules", "Support thresholds are hard to set", "Rules show co-occurrence, not cause"],
            "mistakes": [
                "Ranking by confidence alone, which favours very common items.",
                "Setting minimum support so low that millions of rules appear.",
                "Treating a rule as causal (\"buying bread makes people buy butter\").",
            ],
            "code": '''from itertools import combinations
baskets = [{"bread", "milk", "butter"}, {"bread", "butter", "jam"}, {"milk", "eggs"},
           {"bread", "milk", "butter", "jam"}, {"bread", "butter"}, {"milk", "tea"},
           {"bread", "milk", "eggs", "butter"}, {"eggs", "tea"}, {"bread", "jam"},
           {"bread", "milk", "butter"}, {"milk", "eggs", "tea"}, {"bread", "butter", "jam"}]
N, MIN_SUP, MIN_CONF = len(baskets), 3, 0.7
support = lambda s: sum(s <= b for b in baskets)

# Level 1, then pairs and triples built only from frequent sets (Apriori)
frequent, level = {}, [frozenset([i]) for i in sorted(set().union(*baskets))]
while level:
    kept = [s for s in level if support(s) >= MIN_SUP]
    frequent.update({s: support(s) for s in kept})
    print(f"size {len(level[0])}: counted {len(level):2d} candidates, kept {len(kept)}")
    level = list({a | b for a in kept for b in kept if len(a | b) == len(a) + 1})

# %%
rules = []
for s, sup in frequent.items():
    for b in s:
        A = s - {b}
        if A:
            conf = sup / frequent[A]
            if conf >= MIN_CONF:
                rules.append((sorted(A), b, conf, conf / (frequent[frozenset([b])] / N)))
for A, b, conf, lift in sorted(rules, key=lambda r: -r[3])[:6]:
    print(f"{' + '.join(A):16} -> {b:7} confidence {conf:.2f}  lift {lift:.2f}")''',
            "questions": [
                ("What is the Apriori property and why does it help?", "Every subset of a frequent item set must also be frequent. So if an item set is rare, no larger set containing it needs to be counted, which prunes the search enormously."),
                ("Why is lift better than confidence for ranking rules?", "Confidence can be high simply because the right-hand item is very popular. Lift divides by that popularity, so lift > 1 means the left side genuinely raises the chance of the right side."),
                ("What is the difference between support and confidence?", "Support measures how common an item set is in all transactions. Confidence measures how often the right side appears among transactions that already contain the left side."),
            ],
            "mcq": [
                ("Lift = 1 means A and B are...", ["always bought together", "independent", "never bought together", "the same item"], 1, "A does not change the chance of B."),
                ("Apriori builds candidate triples only from...", ["all items", "frequent pairs", "rare items", "random sets"], 1, "Any triple with a rare pair cannot be frequent."),
                ("Confidence of A → B is...", ["support(A) ÷ support(B)", "support(A and B) ÷ support(A)", "support(B) ÷ N", "lift × N"], 1, "How often B appears when A does."),
            ],
        },
    ],
}
