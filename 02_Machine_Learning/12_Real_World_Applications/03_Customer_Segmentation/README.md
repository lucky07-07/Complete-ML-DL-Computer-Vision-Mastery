# Case Study: Customer Segmentation

> **Time:** about 15 minutes · **Notebook:** [open the notebook](03_customer_segmentation.ipynb)

## Meaning

A shop wants to treat different customers differently: reward the loyal ones, win back the ones who stopped buying. Nobody has labelled the customers, so this is **clustering**. A classic description of each customer is **RFM**:

- **Recency:** days since the last order.
- **Frequency:** orders per year.
- **Monetary value:** money spent per year.

These numbers are very **skewed** (a few customers spend 50 times more), so they are log-transformed and scaled before k-means. The final step matters most: **describe each segment in plain words** and check that it is useful for the business.

## Why we need it

- One of the most common uses of clustering in industry (marketing, retention).
- Shows the full path: feature design, transformation, choosing K, profiling.
- Shows that a clustering score alone does not decide the answer.

## How it works

1. Compute recency, frequency and spend for each customer.
2. Log-transform the skewed columns and standardise them.
3. Run k-means for several K and look at the silhouette score.
4. Profile each segment (median recency, frequency, spend) and give it a name.
5. Choose K by score *and* usefulness; check that segments are stable.

## Architecture

<!-- visual: ml-app-segmentation -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/12_Real_World_Applications/03_Customer_Segmentation/) to play, pause, step and change the settings.

**Try this:** customers are plotted by orders per year and (log) spend, and k-means colours them into segments. The bars on the right show each segment's average recency, orders and spend. Change K: the silhouette is 0.549 for K = 2, 0.516 for K = 3, 0.562 for K = 4 (the best here), 0.528 for K = 5 and 0.496 for K = 6.

## Input → output

| Input | Output |
|---|---|
| For each customer: recency, frequency and spend | A segment number per customer, and a profile (typical values) for each segment |

## Formula

$$
x' = \frac{\log(1 + x) - \mu}{\sigma}, \qquad \min \sum_{i} \lVert x'_i - c_{k(i)} \rVert^2
$$

- $x$: a raw RFM value
- $x'$: the log-transformed, standardised value
- $c_k$: centre of segment k
- $k(i)$: the segment of customer i

## When to use it

- Marketing, retention and pricing decisions where different groups need different actions.
- As exploration before building a predictive model (for example churn).
- Not as a substitute for prediction: segments describe the past, they do not forecast who will leave.

## Example

The code below builds 1,000 **synthetic** customers from four hidden behaviours (no real shop data is used): loyal big spenders, regular small baskets, occasional big orders and lapsed customers. After a log transform and scaling, the silhouette is 0.5511 for K = 2 and 0.5508 for K = 4, practically a tie. K = 4 recovers the hidden groups almost perfectly (98.3% of customers sit in their group's segment) and gives four segments with clear actions: median 9 days since last order and 2,983 a year (loyal), 20 days and 457 (regular), 78 days and 695 (occasional), and 276 days and 83 (lapsed). The score alone would not have chosen it.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| No labels needed | K is a judgement call |
| Simple, explainable segments | Sensitive to scaling and transformations |
| Directly useful for marketing actions | Segments can shift over time |

## Common mistakes

- Clustering raw spend, so a few big customers dominate the distances.
- Choosing K by the silhouette score alone.
- Never naming or profiling the segments, so nobody can act on them.

## Python implementation

```python
import numpy as np, pandas as pd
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

features = np.log1p(df[["recency_days", "orders_per_year", "spend_per_year"]])   # skewed money/time -> log
Z = StandardScaler().fit_transform(features)
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)
    print(f"K = {k}: silhouette {silhouette_score(Z, km.labels_):.4f}")

km = KMeans(n_clusters=4, n_init=10, random_state=0).fit(Z)
df["segment"] = km.labels_
profile = df.groupby("segment").agg(customers=("segment", "size"), recency_days=("recency_days", "median"),
                                    orders_per_year=("orders_per_year", "median"), spend_per_year=("spend_per_year", "median"))
print(profile.round(0))
print("\nhow the segments line up with the hidden true groups:")
ct = pd.crosstab(df.segment, df.true_group)
print(ct)
print(f"customers in the majority true group of their segment: {ct.max(axis=1).sum() / len(df):.1%}")
```

Output:

```text
      recency_days  orders_per_year  avg_order_value  spend_per_year
mean         135.3             11.4             69.8           794.0
50%           58.5              6.0             34.8           416.7
max          976.0             37.0            333.3          6393.9
K = 2: silhouette 0.5511
K = 3: silhouette 0.5166
K = 4: silhouette 0.5508
K = 5: silhouette 0.4837
K = 6: silhouette 0.4452
         customers  recency_days  orders_per_year  spend_per_year
segment                                                          
0              202          78.0              5.0           695.0
1              346         276.0              3.0            83.0
2              151           9.0             24.0          2983.0
3              301          20.0             18.0           457.0

how the segments line up with the hidden true groups:
true_group  lapsed  loyal big spenders  occasional big orders  regular small baskets
segment                                                                             
0                9                   0                    193                      0
1              341                   0                      5                      0
2                0                 150                      0                      1
3                0                   0                      2                    299
customers in the majority true group of their segment: 98.3%
```

## Quick questions

### Interview questions

**Q1. Why log-transform spend before clustering?**
Spend is heavily skewed; without the log, distances are dominated by the few biggest spenders and most customers end up in one segment.

**Q2. How do you choose the number of segments?**
Combine a score (silhouette, elbow) with usefulness: can the business name each segment and act on it differently? Check stability across random seeds or time periods.

**Q3. How would you use the segments afterwards?**
Different campaigns per segment, then measure the effect with an A/B test; or use the segment as a feature in a churn model.

### Check yourself

**1.** RFM stands for...
(a) random forest model (b) recency, frequency, monetary value (c) rate, factor, mean (d) regression, fitting, metrics

**2.** Before k-means on RFM data you should usually...
(a) one-hot encode everything (b) log-transform skewed columns and scale (c) remove all big spenders (d) add labels

**3.** If two values of K have almost the same silhouette...
(a) always take the smaller K (b) pick the one whose segments are most useful and stable (c) average them (d) use K = 1

<details>
<summary><b>Answers</b></summary>

1. **(b) recency, frequency, monetary value.** Three numbers describing buying behaviour.
2. **(b) log-transform skewed columns and scale.** Distances must be comparable.
3. **(b) pick the one whose segments are most useful and stable.** The score does not decide alone.

</details>

---

Previous: [Case Study: Predicting Diabetes Progression](../02_Diabetes_Progression/README.md) · Next: [Case Study: Recommender Systems](../04_Recommender_Systems/README.md)
