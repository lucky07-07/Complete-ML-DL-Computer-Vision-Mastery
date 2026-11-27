# Case Study: Recommender Systems

> **Time:** about 17 minutes · **Notebook:** [open the notebook](04_recommender_systems.ipynb)

## Meaning

A streaming service knows a few ratings from each user and wants to guess the rest, to recommend films each person will probably like. Arrange users as rows and films as columns: the **rating table** is mostly empty (often more than 95%).

**Collaborative filtering** fills it using patterns across users: people who agreed in the past tend to agree again. **Matrix factorisation** gives each user a short vector of hidden tastes and each film a vector of hidden traits (the **factors**, for example *how much action* or *how serious*). The predicted rating is:

- the overall average,
- plus the user's and the film's bias,
- plus the dot product of their two vectors.

The vectors are learned with gradient descent on the known ratings, with **regularisation** to avoid overfitting the few ratings available.

## Why we need it

- Recommendations drive a large share of what people watch, buy and read online.
- Shows how a low-rank model can learn from very sparse data.
- Matrix factorisation won the Netflix Prize era and is the base of many modern systems.

## How it works

1. Collect (user, item, rating) triples; hold out some as a test set.
2. Compute baselines: the overall average and each item's average.
3. Initialise small random user and item vectors with k factors, plus bias terms.
4. For each known rating: error = rating − prediction; nudge the biases and both vectors to reduce it, minus a penalty λ on their size.
5. Choose k and λ by test (or validation) RMSE; recommend the unseen items with the highest predictions.

## Architecture

<!-- visual: ml-app-recommender -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/12_Real_World_Applications/04_Recommender_Systems/) to play, pause, step and change the settings.

**Try this:** purple cells are known ratings, orange cells are predictions and red outlines are held-out test ratings (12 synthetic users, 10 films). With 2 factors and λ = 0.12, the test error (RMSE) ends at 0.494, against 0.805 for predicting each film's average. With 1 factor and λ = 0.1 the model is too simple (0.880). With 5 factors and no regularisation, it memorises the training ratings and the test error rises to 0.891.

## Input → output

| Input | Output |
|---|---|
| A sparse table of known ratings (user, item, rating) | A predicted rating for every user-item pair, and the top unseen items for each user |

## Formula

$$
\hat{r}_{ui} = \mu + b_u + b_i + p_u \cdot q_i, \qquad \min \sum_{(u,i)\,\text{known}} (r_{ui} - \hat{r}_{ui})^2 + \lambda\,(\lVert p_u \rVert^2 + \lVert q_i \rVert^2 + b_u^2 + b_i^2)
$$

- $\mu$: overall average rating
- $b_u, b_i$: user and item bias (a generous user, a popular film)
- $p_u, q_i$: the user's taste vector and the item's trait vector (k numbers each)
- $\lambda$: regularisation strength

## When to use it

- Many users and items, with explicit ratings or implicit signals (clicks, watch time).
- Enough interactions per user and per item to learn their vectors.
- New users or items with no history (cold start) need extra information, such as item descriptions or popularity.

## Example

The code below builds a **synthetic** table of 200 users and 100 films. The ratings come from 2 hidden taste factors plus noise, and about 10% of the cells (2,056 ratings) are known; 411 of them are held out for testing.

- Predicting the overall average gives a test RMSE of 1.133, and each film's average 1.091.
- Matrix factorisation with 2 factors and λ = 0.05 reaches 0.804.
- With 1 factor it reaches only 1.092.
- With 10 factors and no regularisation, the training error falls to 0.146 but the test error rises to 1.097 (overfitting); adding λ = 0.1 brings it back to 0.949.

For user 0, the five top recommendations have predicted ratings from 4.63 down to 4.19, and their true hidden ratings are 5, 4, 4, 3 and 4. That user's average true rating is 3.16.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Learns from sparse data | Cold start for new users and items |
| Factors often have meaning (genres, tone) | Needs tuning of k and λ |
| Fast to train and to predict | Popular items can dominate; diversity needs extra care |

## Common mistakes

- Evaluating on ratings that were used for training.
- Too many factors without regularisation (overfitting the few ratings).
- Optimising only rating error, when the real goal is the quality of the top few recommendations.

## Python implementation

```python
import numpy as np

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

predict = factorise(2, 0.05)
u = 0
unseen = np.where(~rated[u])[0]
scores = predict(np.full(len(unseen), u), unseen)
top = unseen[np.argsort(-scores)[:5]]
print(f"user {u}: top 5 recommended films {top.tolist()}")
print(f"  predicted ratings {np.round(np.sort(scores)[::-1][:5], 2).tolist()}")
print(f"  true (hidden) ratings {full[u, top].tolist()}; user's average true rating over all films {full[u].mean():.2f}")
```

Output:

```text
2056 ratings (10% of the table); train 1645, test 411
baseline: overall average      test RMSE 1.133
baseline: each film's average  test RMSE 1.091
factors  1, lambda 0.05: train RMSE 0.684, test RMSE 1.092
factors  2, lambda 0.05: train RMSE 0.409, test RMSE 0.804
factors  2, lambda 0.00: train RMSE 0.391, test RMSE 0.826
factors 10, lambda 0.00: train RMSE 0.146, test RMSE 1.097
factors 10, lambda 0.10: train RMSE 0.315, test RMSE 0.949
user 0: top 5 recommended films [62, 86, 19, 75, 84]
  predicted ratings [4.63, 4.41, 4.26, 4.24, 4.19]
  true (hidden) ratings [5.0, 4.0, 4.0, 3.0, 4.0]; user's average true rating over all films 3.16
```

## Quick questions

### Interview questions

**Q1. What is the cold-start problem?**
A new user or item has no ratings, so it has no learned vector. Systems fall back on popularity, ask a few questions, or use content features (genre, description).

**Q2. Why add user and item biases?**
Some users rate everything high and some films are liked by everyone; the biases capture this, so the factors can focus on taste.

**Q3. How would you evaluate a recommender beyond RMSE?**
Ranking metrics on held-out interactions (precision@k, recall@k, NDCG), coverage and diversity, and ultimately an online A/B test.

### Check yourself

**1.** Collaborative filtering uses...
(a) only item descriptions (b) patterns in the ratings of many users (c) the user's age (d) a fixed list of bestsellers

**2.** In matrix factorisation, a predicted rating is mainly...
(a) the sum of all ratings (b) a dot product of user and item vectors (plus biases) (c) a random number (d) the item's price

**3.** Many factors and no regularisation tends to...
(a) underfit (b) overfit the known ratings (c) fix cold start (d) reduce training error to the baseline

<details>
<summary><b>Answers</b></summary>

1. **(b) patterns in the ratings of many users.** Similar users help each other.
2. **(b) a dot product of user and item vectors (plus biases).** Plus the overall average and biases.
3. **(b) overfit the known ratings.** Training error falls, test error rises.

</details>

---

Previous: [Case Study: Customer Segmentation](../03_Customer_Segmentation/README.md)
