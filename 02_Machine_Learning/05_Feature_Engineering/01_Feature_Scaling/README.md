# Feature Scaling

> **Time:** about 12 minutes · **Notebook:** [open the notebook](01_feature_scaling.ipynb)

## Meaning

**Feature scaling** changes the range of each numeric feature so they are comparable. Income in rupees (lakhs) and age in years live on very different scales; a model that measures distance would treat a ₹1,000 difference as far bigger than a 30-year age gap.

*Analogy:* comparing a race time in seconds with a height in kilometres. Before you add them up, you convert both to a common scale.

## Why we need it

- Distance-based models (k-NN, k-means, SVM with an RBF kernel) depend on it completely.
- Gradient descent converges much faster when features have similar ranges.
- Regularisation (ridge, lasso) penalises all weights equally, which is only fair if features are on the same scale.

## How it works

1. **Min-max scaling:** x' = (x − min) ÷ (max − min), which maps to 0..1.
2. **Standardisation:** x' = (x − mean) ÷ standard deviation, giving mean 0 and spread 1.
3. **Robust scaling:** x' = (x − median) ÷ IQR, which ignores extreme values.
4. Learn min, max, mean or median from the **training set only**, then apply the same numbers to validation and test data.

## Architecture

<!-- visual: ml-scaling -->

> Interactive diagram: open this lesson on the [course website](https://lucky07-07.github.io/Complete-ML-DL-Computer-Vision-Mastery/02_Machine_Learning/05_Feature_Engineering/01_Feature_Scaling/) to play, pause, step and change the settings.

**Try this:** the left panel is drawn to scale: age is squashed into a thin line, so the 5 nearest neighbours of the purple person are just people with similar incomes. After scaling (right), age counts too and k-NN accuracy jumps from about 53% to about 89%. Switch the scaler to *none*, then add the income outlier and compare *min-max* with *robust*.

## Input → output

| Input | Output |
|---|---|
| Numeric feature columns with different units and ranges | The same columns on comparable scales (same rows, same order) |

## Formula

$$
x'_{\text{std}} = \frac{x - \mu}{\sigma}, \qquad x'_{\text{minmax}} = \frac{x - x_{\min}}{x_{\max} - x_{\min}}, \qquad x'_{\text{robust}} = \frac{x - \text{median}}{\text{IQR}}
$$

- $\mu, \sigma$: mean and standard deviation of the feature in the training set
- $\text{IQR}$: interquartile range: the 75th minus the 25th percentile

## When to use it

- Always for k-NN, k-means, SVM, PCA, neural networks and regularised linear models.
- Robust scaling when there are outliers.
- Not needed for tree-based models (decision trees, random forests, boosting): they only compare a feature with a threshold.

## Example

On the wine dataset (13 chemical measurements with very different ranges), k-NN reaches 72% test accuracy on raw features and 96% after scaling (min-max, standard and robust all give 96% here). A random forest scores 100% with or without scaling.

## Advantages and limitations

| Advantages | Limitations |
|---|---|
| Cheap and simple | Must be fitted on training data only |
| Big gains for distance and gradient-based models | Min-max is sensitive to outliers |
| Makes regularisation fair | Adds a step you must repeat at prediction time |

## Common mistakes

- Fitting the scaler on the whole dataset before splitting: information from the test set leaks in.
- Scaling the target or one-hot columns without thinking about it.
- Forgetting to apply the same fitted scaler to new data in production.

## Python implementation

```python
from sklearn.datasets import load_wine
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

for name, scaler in [("no scaling", None), ("min-max", MinMaxScaler()), ("standard", StandardScaler()), ("robust", RobustScaler())]:
    steps = [scaler] if scaler else []
    model = make_pipeline(*steps, KNeighborsClassifier(n_neighbors=5)).fit(X_tr, y_tr)
    print(f"k-NN with {name:10s}: test accuracy {model.score(X_te, y_te):.3f}")

rf_raw = RandomForestClassifier(random_state=0).fit(X_tr, y_tr).score(X_te, y_te)
rf_std = make_pipeline(StandardScaler(), RandomForestClassifier(random_state=0)).fit(X_tr, y_tr).score(X_te, y_te)
print(f"random forest: raw {rf_raw:.3f}, standardised {rf_std:.3f}")
```

Output:

```text
feature ranges (min..max) of the first 3 columns:
  column 0:   11.41 ..   14.83
  column 1:    0.74 ..    5.80
  column 2:    1.70 ..    3.23
column 12 (proline): 278.0 .. 1680.0
k-NN with no scaling: test accuracy 0.722
k-NN with min-max   : test accuracy 0.963
k-NN with standard  : test accuracy 0.963
k-NN with robust    : test accuracy 0.963
random forest: raw 1.000, standardised 1.000
```

## Quick questions

### Interview questions

**Q1. Standardisation or min-max scaling?**
Standardisation is the usual default and copes better with outliers; min-max is handy when you need a fixed 0..1 range (for example, image pixels). Robust scaling is best when there are strong outliers.

**Q2. Why fit the scaler only on training data?**
The test set must act like unseen future data. Using its mean or max to scale would leak information about it into training.

**Q3. Do decision trees need scaling?**
No. A tree splits on thresholds of one feature at a time, and rescaling a feature does not change the order of its values.

### Check yourself

**1.** After standardisation, a feature has...
(a) range 0..1 (b) mean 0 and standard deviation 1 (c) median 0 and IQR 1 (d) no negative values

**2.** Which model is least affected by scaling?
(a) k-NN (b) SVM (c) random forest (d) k-means

**3.** One huge outlier squashes all other values close to 0 with...
(a) min-max scaling (b) robust scaling (c) no scaling (d) one-hot encoding

<details>
<summary><b>Answers</b></summary>

1. **(b) mean 0 and standard deviation 1.** That is the definition of standardisation.
2. **(c) random forest.** Trees compare one feature with a threshold, so the scale does not matter.
3. **(a) min-max scaling.** The outlier becomes the max, so everyone else is divided by a huge range.

</details>

---

Next: [Encoding Categorical Features](../02_Encoding_Categorical_Features/README.md)
