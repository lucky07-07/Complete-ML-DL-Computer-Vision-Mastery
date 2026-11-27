# Association Rules (Apriori)

> **Time:** about 14 minutes · **Notebook:** [open the notebook](08_association_rules.ipynb)

## Meaning

**Association rule mining** finds items that often appear **together** in transactions, and turns them into rules like **{bread, butter} → {jam}**. Three numbers judge a rule: **support** (how often the items appear together), **confidence** (how often the rule is right when its left side appears) and **lift** (how much more likely the right side is because of the left side). The **Apriori** algorithm finds frequent item sets efficiently.

## Why we need it

- Market-basket analysis: shelf placement, bundles and recommendations.
- Finds co-occurrence patterns in any set-like data (symptoms, web pages visited, software packages).
- Results are human-readable rules.

## How it works

1. Count how often each single item appears; keep items above a **minimum support**.
2. Build candidate pairs only from frequent items (the **Apriori property**: every subset of a frequent set must be frequent).
3. Count the pairs; keep the frequent ones. Repeat for triples, and so on.
4. From each frequent set, form rules A → B and keep those above a **minimum confidence**.
5. Rank rules by lift (above 1 means a real positive association).

## Architecture

<!-- visual: ml-apriori -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/04_Unsupervised_Learning/08_Association_Rules/) to play, pause, step and change the settings.

**Try this:** watch the highlighted baskets as each candidate is counted. Raise *minimum support* to 6: half the items drop out and only one pair survives. In the *Rules* phase, compare confidence and lift: a rule can have high confidence just because its right side is common; lift corrects for that.

## Input → output

| Input | Output |
|---|---|
| A list of transactions (sets of items) | Frequent item sets and rules with support, confidence and lift |

## Formula

$$
\text{support}(A) = \frac{\#\{\text{baskets} \supseteq A\}}{N}, \quad \text{conf}(A\to B) = \frac{\text{support}(A\cup B)}{\text{support}(A)}, \quad \text{lift}(A \to B) = \frac{\text{conf}(A\to B)}{\text{support}(B)}
$$

- $N$: number of transactions
- $A, B$: item sets: the rule's left and right side

## When to use it

- Transaction data: shopping baskets, clicks, prescriptions.
- When you want readable rules rather than a black-box recommender.
- Not for numeric prediction; and with thousands of items use FP-Growth or a recommender model.

## Example

A supermarket finds {nappies} → {baby wipes} with confidence 0.6 and lift 3. It places the two products near each other and offers a bundle discount.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Readable rules | Can produce huge numbers of rules |
| No labels needed | Support thresholds are hard to set |
| Apriori pruning avoids counting hopeless sets | Rules show co-occurrence, not cause |

## Common mistakes

- Ranking by confidence alone, which favours very common items.
- Setting minimum support so low that millions of rules appear.
- Treating a rule as causal ("buying bread makes people buy butter").

## Python implementation

```python
from itertools import combinations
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

rules = []
for s, sup in frequent.items():
    for b in s:
        A = s - {b}
        if A:
            conf = sup / frequent[A]
            if conf >= MIN_CONF:
                rules.append((sorted(A), b, conf, conf / (frequent[frozenset([b])] / N)))
for A, b, conf, lift in sorted(rules, key=lambda r: -r[3])[:6]:
    print(f"{' + '.join(A):16} -> {b:7} confidence {conf:.2f}  lift {lift:.2f}")
```

Output:

```text
size 1: counted  6 candidates, kept 6
size 2: counted 15 candidates, kept 6
size 3: counted  6 candidates, kept 2
size 4: counted  1 candidates, kept 0
bread + milk     -> butter  confidence 1.00  lift 1.71
jam              -> bread   confidence 1.00  lift 1.50
butter           -> bread   confidence 1.00  lift 1.50
bread            -> butter  confidence 0.88  lift 1.50
butter + milk    -> bread   confidence 1.00  lift 1.50
butter + jam     -> bread   confidence 1.00  lift 1.50
```

## Quick questions

### Interview questions

**Q1. What is the Apriori property and why does it help?**
Every subset of a frequent item set must also be frequent. So if an item set is rare, no larger set containing it needs to be counted, which prunes the search enormously.

**Q2. Why is lift better than confidence for ranking rules?**
Confidence can be high simply because the right-hand item is very popular. Lift divides by that popularity, so lift > 1 means the left side genuinely raises the chance of the right side.

**Q3. What is the difference between support and confidence?**
Support measures how common an item set is in all transactions. Confidence measures how often the right side appears among transactions that already contain the left side.

### Check yourself

**1.** Lift = 1 means A and B are...
(a) always bought together (b) independent (c) never bought together (d) the same item

**2.** Apriori builds candidate triples only from...
(a) all items (b) frequent pairs (c) rare items (d) random sets

**3.** Confidence of A → B is...
(a) support(A) ÷ support(B) (b) support(A and B) ÷ support(A) (c) support(B) ÷ N (d) lift × N

<details>
<summary><b>Answers</b></summary>

1. **(b) independent.** A does not change the chance of B.
2. **(b) frequent pairs.** Any triple with a rare pair cannot be frequent.
3. **(b) support(A and B) ÷ support(A).** How often B appears when A does.

</details>

---

Previous: [Anomaly Detection with Isolation Forest](../07_Anomaly_Detection/README.md)
