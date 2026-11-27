# Lesson 03 - Graphs, Coordinates and Distance

> - **Prerequisites:** [Lesson 02 - Linear equations and systems](../02_Linear_Equations/README.md)
> - **Notebook:** [03_graphs_and_coordinates.ipynb](03_graphs_and_coordinates.ipynb)
> - **Next:** [Lesson 04 - Exponents and logarithms](../04_Exponents_and_Logarithms/README.md)
> - **Time:** about 50 minutes of reading plus 20 minutes in the notebook
> - **Hardware:** any laptop; the notebook runs in a few seconds

---

## 1. Simple Definition

A **coordinate plane** is a flat grid with two number lines that cross at right angles: the horizontal **x-axis** and the vertical **y-axis**. They meet at the **origin** $(0, 0)$.

Every point is written as a pair $(x, y)$: how far right (or left, if negative) and how far up (or down). The point $(3, 2)$ is 3 steps right and 2 steps up.

A **graph** of a function is the set of all points $(x, f(x))$. It turns a rule into a picture.

**Distance** between two points is the length of the straight line joining them, found with Pythagoras' theorem.

In machine learning, every data point is a point in a space with one axis per feature (**feature space**). Similar examples are close together, so "how far apart are these two points?" becomes "how similar are these two examples?".

> **New words**
> - **Axis (plural axes):** one of the number lines.
> - **Quadrant:** one of the four regions the axes cut the plane into.
> - **Slope:** how steep a line is: rise divided by run.
> - **Intercept:** where a line crosses the y-axis.
> - **Feature space:** a space with one axis for each feature of the data.

---

## 2. Why Do We Need It?

- **To see data.** A scatter plot of 1,000 points shows patterns that a table of 1,000 rows hides.
- **To read every chart in ML:** loss curves, decision boundaries, ROC curves, embeddings. All are graphs on coordinate axes.
- **Because similarity is distance.** k-nearest neighbours, k-means clustering, and image retrieval all ask "which points are closest?".
- **To understand slope**, which becomes the derivative in calculus and the gradient in gradient descent.
- **To understand loss shapes:** squared error is a U-shaped graph and absolute error a V-shaped one (section 5c).
- **To avoid a classic bug:** distances depend on units, so features on very different scales give misleading answers (section 5e).

---

## 3. Real-World Example

**Exam prediction from study habits.** Ten (made-up) students recorded hours studied and hours slept before an exam, and whether they passed. A new student studied 5 hours and slept 6. Should we expect a pass?

Plot each student as a point (studied, slept) and measure the distance from the new student $(5, 6)$ to everyone. The notebook's five nearest:

| Rank | Studied | Slept | Passed? | Distance |
|---|---|---|---|---|
| 1 | 4 | 5 | No | 1.414 |
| 2 | 5 | 8 | Yes | 2.000 |
| 3 | 6 | 8 | Yes | 2.236 |
| 4 | 7 | 7 | Yes | 2.236 |
| 5 | 7 | 8 | Yes | 2.828 |

Ranks 3 and 4 are tied; both students passed, so the tie does not change any answer here.

- Look at only the **1** nearest: a fail → predict **FAIL**.
- Look at the **3** nearest: 2 of 3 passed → predict **PASS**.
- Look at the **5** nearest: 4 of 5 passed → predict **PASS**.

This is the **k-nearest neighbours** method, built only from coordinates and the distance formula. Notice that the answer depends on $k$: one unusual neighbour can flip a 1-NN prediction.

---

## 4. How Does It Work?

1. **Draw two axes** crossing at the origin. Right and up are positive.
2. **Plot a point $(x, y)$:** go $x$ along the horizontal axis, then $y$ up or down.
3. **Graph a function:** compute $y = f(x)$ for many $x$ values and join the points.
4. **Slope of a line through two points:** rise ÷ run $= \frac{y_2 - y_1}{x_2 - x_1}$.
5. **Distance between two points:** make a right-angled triangle with the run and rise as its two short sides; the distance is the long side, $\sqrt{\text{run}^2 + \text{rise}^2}$.
6. **Midpoint:** average the x values and average the y values.
7. **In ML:** give each feature its own axis, put features on similar scales, then use distance as a measure of similarity.

---

## 5. Visual Explanation

### 5a. The coordinate plane

![Four points in the four quadrants with their coordinates](images/fig01_coordinate_plane.png)

**What to notice:** the signs tell you the quadrant. $A(3, 2)$ is in quadrant I (+, +); $B(-2, 4)$ in II (−, +); $C(-3, -1)$ in III (−, −); $D(2, -3)$ in IV (+, −).

### 5b. Slope, distance and midpoint

![P(1, 2) and Q(4, 6) with the run of 3, rise of 4, distance of 5 and the midpoint (2.5, 4)](images/fig02_slope_distance.png)

**What to notice:** run 3 and rise 4 make a right-angled triangle whose long side is 5 (the famous 3-4-5 triangle). The slope is $\frac{4}{3} \approx 1.3333$, and the line crosses the y-axis at $\frac{2}{3} \approx 0.6667$.

### 5c. Shapes you will meet again and again

![Four graphs: a straight line, the U-shaped x squared, the V-shaped absolute value, and the square root](images/fig03_graph_shapes.png)

| Graph | Shape | Where it appears in ML |
|---|---|---|
| $y = 2x + 1$ | straight line | linear regression prediction |
| $y = x^2$ | U (smooth) | squared error, the MSE loss |
| $y = \lvert x \rvert$ | V (sharp corner) | absolute error, the MAE loss |
| $y = \sqrt{x}$ | rises fast, then slowly; only $x \ge 0$ | the square root inside the distance formula and RMSE |

**What to notice:** the U grows fast for big errors ($3^2 = 9$), the V grows steadily ($\lvert 3 \rvert = 3$). That is why squared error punishes large mistakes more.

### 5d. Data points in feature space

![Ten students as points; the new student is a star; dotted lines join it to its 3 nearest neighbours](images/fig04_feature_space_knn.png)

**What to notice:** passed students (circles) cluster at the top right, failed students (crosses) at the bottom left. The new student sits between the groups, which is why the prediction changes with $k$.

### 5e. Units change distances

![Left: in raw units, area dominates and B looks much closer to A. Right: after scaling to 0..1, C is slightly closer](images/fig05_scaling_changes_distance.png)

Three houses: A (1200 sq ft, 3 bedrooms), B (1250 sq ft, 1 bedroom), C (1500 sq ft, 3 bedrooms).

| Distance from A | Raw units | After min-max scaling to 0..1 |
|---|---|---|
| to B | 50.04 | 1.0138 |
| to C | 300.0 | 1.0 |

**What to notice:** in raw units, B looks six times closer than C, only because area is measured in hundreds and bedrooms in ones; the 2-bedroom difference almost vanishes. After scaling, C (same bedrooms) is slightly closer than B. The closest house depends on units unless you scale.

---

## 6. Mathematical Understanding

### 6a. Slope and the equation of a line

For points $P(x_1, y_1)$ and $Q(x_2, y_2)$:

$$m = \frac{y_2 - y_1}{x_2 - x_1} \qquad c = y_1 - m x_1 \qquad y = mx + c$$

For $P(1, 2)$, $Q(4, 6)$: $m = \frac{4}{3}$, $c = 2 - \frac{4}{3} = \frac{2}{3}$.

| Slope | Line |
|---|---|
| $m > 0$ | goes up to the right |
| $m < 0$ | goes down to the right |
| $m = 0$ | flat |
| run $= 0$ | vertical; slope undefined (division by 0) |

### 6b. Distance (Pythagoras)

$$d(P, Q) = \sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2} = \sqrt{3^2 + 4^2} = \sqrt{25} = 5$$

### 6c. Midpoint

$$M = \left(\frac{x_1 + x_2}{2}, \frac{y_1 + y_2}{2}\right) = \left(\frac{1 + 4}{2}, \frac{2 + 6}{2}\right) = (2.5, 4)$$

### 6d. More than two dimensions

With $n$ features, a data point is $\mathbf{p} = (p_1, \dots, p_n)$, and the **Euclidean distance** is

$$d(\mathbf{p}, \mathbf{q}) = \sqrt{\sum_{i=1}^{n} (p_i - q_i)^2}$$

The notebook checks two cases: the length of $(1, 2, 2)$ is $\sqrt{1 + 4 + 4} = 3$, and the distance between $(1, 0, 3, 2)$ and $(0, 2, 1, 2)$ is $\sqrt{1 + 4 + 4 + 0} = 3$. We cannot draw 4-D space, but the formula does not care.

### 6e. Min-max scaling

$$x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$

maps each feature to the range 0..1. For area: $\frac{1250 - 1200}{1500 - 1200} = \frac{50}{300} = 0.1667$ for house B, which is the 0.1667 in the notebook's scaled table.

### 6f. Solved example

*Two cafés are at $(2, 3)$ and $(8, 11)$ on a city grid (km). How far apart are they, and where is the halfway point?*

Run $= 6$, rise $= 8$, distance $= \sqrt{36 + 64} = 10$ km. Midpoint $= (5, 7)$. Slope $= \frac{8}{6} = \frac{4}{3}$.

---

## 7. Python Implementation

```python
import numpy as np

P = np.array([1, 2]); Q = np.array([4, 6])
run, rise = Q - P
print(rise / run)                          # slope 1.333...
print(np.sqrt(run**2 + rise**2))           # 5.0
print(np.linalg.norm(Q - P))               # 5.0, the same with one call
print((P + Q) / 2)                         # [2.5 4. ]

# k-nearest neighbours from scratch
students = np.array([[6, 8], [7, 7], [8, 6], [5, 8], [7, 8],
                     [2, 5], [3, 4], [1, 6], [4, 5], [2, 7]])
passed = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
new = np.array([5, 6])

dist = np.linalg.norm(students - new, axis=1)
order = np.argsort(dist, kind="stable")
for k in (1, 3, 5):
    votes = passed[order[:k]]
    print(k, "PASS" if votes.mean() > 0.5 else "FAIL")   # 1 FAIL, 3 PASS, 5 PASS

# scaling changes which point is closest
houses = np.array([[1200, 3], [1250, 1], [1500, 3]])
lo, hi = houses.min(axis=0), houses.max(axis=0)
scaled = (houses - lo) / (hi - lo)
print(np.linalg.norm(houses[1:] - houses[0], axis=1))    # [ 50.04 300.  ]
print(np.linalg.norm(scaled[1:] - scaled[0], axis=1))    # [1.0138 1.    ]
```

---

## 8. Code Explanation

| Line | What it does |
|---|---|
| `run, rise = Q - P` | Subtracts the points element by element, giving `[3, 4]`, and unpacks the two numbers into two variables. |
| `np.linalg.norm(Q - P)` | The length of a vector: square, add, square root. Exactly the distance formula. |
| `students - new` | **Broadcasting:** NumPy subtracts `new` from every row of `students` at once. |
| `np.linalg.norm(..., axis=1)` | Computes one length per row, so we get ten distances. |
| `np.argsort(dist, kind="stable")` | The positions that would sort the distances, nearest first. "Stable" keeps tied items in their original order, so results are repeatable. |
| `passed[order[:k]]` | The labels of the k nearest students. |
| `votes.mean() > 0.5` | Majority vote: more than half passed → predict PASS. |
| `houses.min(axis=0)` | The smallest value of each column (each feature). |
| `(houses - lo) / (hi - lo)` | Min-max scaling, applied to every house and both features at once. |

---

## 9. Practical Applications

| Where | Coordinates | Distance used for |
|---|---|---|
| Maps and ride apps | latitude, longitude | nearest driver, trip length |
| Recommendation ("people like you") | a user's ratings as a long vector | finding similar users |
| k-nearest neighbours | features of each example | voting among the closest examples |
| k-means clustering | features | assigning points to the nearest centre |
| Face recognition | an embedding vector per face (e.g. 128 numbers) | same person if the distance is small |
| Images | pixel (row, column) positions | object centres, box sizes, IoU of boxes |
| Training plots | (epoch, loss) | reading whether a model is still improving |

---

## 10. Advantages and Limitations

Of using Euclidean distance as similarity:

| Advantages | Limitations |
|---|---|
| Simple and intuitive: "close" means "similar" | Depends on units; features must be scaled (section 5e) |
| Works in any number of dimensions | In very many dimensions, all points become roughly equally far apart (the "curse of dimensionality") |
| Fast to compute with NumPy | Treats every feature as equally important unless you weight them |
| Easy to visualise in 2-D | Not ideal for text or embeddings, where the angle (cosine similarity) often works better |

---

## 11. Comparison

| | Euclidean distance | Manhattan distance | Cosine similarity |
|---|---|---|---|
| Formula (2-D) | $\sqrt{\Delta x^2 + \Delta y^2}$ | $\lvert\Delta x\rvert + \lvert\Delta y\rvert$ | $\frac{\mathbf{p} \cdot \mathbf{q}}{\lVert\mathbf{p}\rVert\,\lVert\mathbf{q}\rVert}$ |
| $P(1, 2)$ to $Q(4, 6)$ | 5 | 7 | compares direction, not distance |
| Picture | a straight line ("as the crow flies") | walking along city blocks | the angle between two arrows |
| Common in | KNN, k-means | grid problems, robust settings | text and embedding similarity |

| | Raw features | Min-max scaling | Standardisation |
|---|---|---|---|
| Formula | $x$ | $\frac{x - x_{\min}}{x_{\max} - x_{\min}}$ | $\frac{x - \mu}{\sigma}$ |
| Range | whatever the units are | 0 to 1 | mostly about -3 to 3 |
| Weakness | large-unit features dominate distance | one extreme value squashes the rest | none as severe; the usual default |

---

## 12. Interview Questions and Answers

### Beginner

**Q1. What do the coordinates $(3, -2)$ mean?**
Start at the origin, go 3 units right along the x-axis and 2 units down. The point is in quadrant IV.

**Q2. How do you find the slope of a line through two points?**
Rise over run: $\frac{y_2 - y_1}{x_2 - x_1}$. For $(1, 2)$ and $(4, 6)$, $\frac{4}{3}$.

**Q3. How do you find the distance between two points?**
Pythagoras: $\sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2}$. For $(1, 2)$ and $(4, 6)$, $\sqrt{9 + 16} = 5$.

**Q4. What does the intercept of a line mean?**
The y value where the line crosses the y-axis, i.e. the output when $x = 0$. In $y = mx + c$ it is $c$; in a model it is the bias $b$.

**Q5. What is feature space?**
A space with one axis per feature. Each data point is a point in it; two features give a 2-D plot, 100 features give a 100-D space we cannot draw but can compute in.

### Intermediate

**Q6. Why is distance useful in machine learning?**
It measures similarity. Methods such as k-nearest neighbours, k-means and face matching assume that examples close together in feature space are alike.

**Q7. Why must features be scaled before using distance?**
Distance adds squared differences across features, so a feature measured in large units dominates. In the notebook, area differences of 50 and 300 swamped a 2-bedroom difference; after scaling, the ranking of nearest houses changed.

**Q8. In k-NN, why can 1-NN and 3-NN give different predictions?**
1-NN trusts a single neighbour, which may be unusual. With the new student at $(5, 6)$, the nearest student failed, but 2 of the 3 nearest passed. Larger $k$ smooths out single odd points but can blur real boundaries.

**Q9. What is the difference between Euclidean and Manhattan distance?**
Euclidean is the straight-line distance (5 between $(1, 2)$ and $(4, 6)$). Manhattan adds the absolute differences along each axis (3 + 4 = 7), like walking city blocks.

**Q10. What is the slope of a vertical line, and why?**
Undefined, because the run is 0 and dividing by zero is not allowed.

### Advanced

**Q11. Write Euclidean distance in vector form and relate it to the dot product.**
$d(\mathbf{p}, \mathbf{q}) = \lVert\mathbf{p} - \mathbf{q}\rVert = \sqrt{(\mathbf{p} - \mathbf{q}) \cdot (\mathbf{p} - \mathbf{q})}$. Expanding gives $\lVert\mathbf{p}\rVert^2 + \lVert\mathbf{q}\rVert^2 - 2\,\mathbf{p} \cdot \mathbf{q}$, a trick libraries use to compute all pairwise distances quickly with matrix multiplication.

**Q12. What is the curse of dimensionality for distance-based methods?**
As the number of features grows, the distances between random points become more and more similar, so "nearest" carries less information, and you need far more data to fill the space. Feature selection or dimensionality reduction (PCA) helps.

**Q13. When is cosine similarity preferred over Euclidean distance?**
When direction matters more than size, such as text represented by word counts: a long and a short document on the same topic point the same way but are far apart in Euclidean distance. Embedding search usually uses cosine similarity.

**Q14. Why is the MSE loss graph a U and the MAE loss graph a V, and why does that matter for training?**
Squared error $e^2$ is smooth with slope $2e$, which shrinks near the minimum, so gradient steps naturally get smaller. Absolute error $\lvert e \rvert$ has a constant slope of ±1 and a corner at 0, so gradient steps do not shrink, but it is less sensitive to outliers.

**Q15. Min-max scaling vs standardisation: which is safer with outliers?**
Standardisation. With min-max, one extreme value becomes the max and squashes all other values into a tiny range. Standardisation uses the mean and standard deviation, which an outlier affects less severely. Robust scaling (median and interquartile range) is safer still.

### Scenario-based

**S1. Your k-NN model's accuracy jumps from 60% to 85% after you add `StandardScaler`. Your colleague is surprised. Explain.**
Before scaling, the feature with the largest units (say, income in rupees) decided almost every distance, and the other features were ignored. Scaling gave every feature a fair vote.

**S2. You plot training loss against epochs and the curve is flat from the start. What could the graph be hiding?**
Check the axis scale: early huge values can make later changes look flat. Try a log scale on the y-axis (lesson 04), and check that the learning rate is not 0 and that the model is actually updating.

**S3. A recommendation system based on raw purchase counts always recommends products to heavy shoppers. Why, and what would you try?**
Euclidean distance on raw counts is dominated by how much people buy, not what they buy. Normalising each user's vector or using cosine similarity compares tastes (directions) instead of volumes.

---

## 13. MCQs

Try all ten before opening the answers.

**1.** The point $(-2, 4)$ lies in which quadrant?
(a) I (b) II (c) III (d) IV

**2.** The slope of the line through $(1, 2)$ and $(4, 6)$ is:
(a) 3/4 (b) 4/3 (c) 1 (d) 2

**3.** The distance between $(1, 2)$ and $(4, 6)$ is:
(a) 7 (b) 25 (c) 5 (d) 3.5

**4.** The midpoint of $(1, 2)$ and $(4, 6)$ is:
(a) (2.5, 4) (b) (3, 4) (c) (5, 8) (d) (1.5, 2)

**5.** Which graph has the shape of the squared-error loss?
(a) a straight line (b) a U (c) a V (d) a flat line

**6.** The Euclidean length of $(1, 2, 2)$ is:
(a) 5 (b) 9 (c) 3 (d) √5

**7.** In the notebook, with the new student at $(5, 6)$, 1-NN predicts:
(a) PASS (b) FAIL (c) a tie (d) nothing

**8.** Why must features be scaled before k-NN?
(a) to make the code faster (b) so that features with large units do not dominate the distance (c) to remove missing values (d) because k-NN needs negative numbers

**9.** The slope of a vertical line is:
(a) 0 (b) 1 (c) undefined (d) infinite and negative

**10.** Manhattan distance from $(1, 2)$ to $(4, 6)$ is:
(a) 5 (b) 7 (c) 12 (d) 25

<details>
<summary><b>Answers and explanations</b></summary>

1. **(b) II.** x negative, y positive.
2. **(b) 4/3.** Rise 4, run 3.
3. **(c) 5.** $\sqrt{3^2 + 4^2}$.
4. **(a) (2.5, 4).** Average each coordinate.
5. **(b) a U.** $y = x^2$ is a smooth U; $\lvert x \rvert$ is the V.
6. **(c) 3.** $\sqrt{1 + 4 + 4} = \sqrt{9}$.
7. **(b) FAIL.** The single nearest student, at $(4, 5)$ with distance 1.414, failed.
8. **(b)** Raw area differences of 50 and 300 hid a 2-bedroom difference.
9. **(c) undefined.** The run is 0.
10. **(b) 7.** $\lvert 3 \rvert + \lvert 4 \rvert$.

</details>

---

## 14. Practice Exercises

1. **By hand:** for $(-1, 3)$ and $(5, 11)$, find the slope, the distance and the midpoint. (Answers: $\frac{4}{3}$, 10, $(2, 7)$.)
2. **Plot:** in the notebook, add a point $E(0, -4)$. Which quadrant is it in? (Trick question: points on an axis are in no quadrant.)
3. **Graph shapes:** add $y = x^3$ and $y = \frac{1}{x}$ to the graph-shapes figure. Which one has a domain problem?
4. **k-NN:** move the new student to $(3, 7)$. What do $k = 1, 3, 5$ predict now? Explain with the plot.
5. **Manhattan:** change `np.linalg.norm` to `np.abs(students - new).sum(axis=1)`. Does the 3-NN prediction for $(5, 6)$ change?
6. **Scaling:** add a fourth house D (1210 sq ft, 5 bedrooms). Which house is closest to A in raw units, and after scaling?
7. **4-D distance by hand:** distance between $(2, 0, 1, 4)$ and $(0, 1, 3, 0)$. (Answer: $\sqrt{4 + 1 + 4 + 16} = 5$.)
8. **Think:** your phone shows "restaurants near you". What are the coordinates and what distance is it probably using?

---

## 15. Quick Revision

- **Point** $(x, y)$: right/left then up/down from the origin. Signs give the **quadrant**.
- **Graph** of $f$ = all points $(x, f(x))$.
- **Slope** $m = \frac{y_2 - y_1}{x_2 - x_1}$ (rise/run); **intercept** = $y$ at $x = 0$. $P(1, 2), Q(4, 6)$: slope $\frac{4}{3}$.
- **Distance** $= \sqrt{\Delta x^2 + \Delta y^2}$ (Pythagoras): 5 for $P$ to $Q$. **Midpoint** $(2.5, 4)$.
- In $n$ dimensions: $\sqrt{\sum (p_i - q_i)^2}$ = `np.linalg.norm(p - q)`.
- Shapes: line (prediction), **U** $x^2$ (MSE), **V** $\lvert x \rvert$ (MAE), $\sqrt{x}$ (only $x \ge 0$).
- **Feature space:** one axis per feature; close = similar.
- **k-NN:** vote among the $k$ nearest; $k = 1$ gave FAIL, $k = 3$ PASS for the new student.
- **Scale features** before using distance: raw B 50.04 vs C 300; scaled B 1.0138 vs C 1.0.
- Euclidean (straight line), Manhattan (city blocks), cosine (angle).

---

## 16. Further Reading

- M. P. Deisenroth, A. A. Faisal, C. S. Ong, *Mathematics for Machine Learning*, section 3.1–3.3 "Norms, Inner Products, Lengths and Distances". Free at [mml-book.github.io](https://mml-book.github.io/).
- scikit-learn User Guide, *Nearest Neighbors*: [scikit-learn.org/stable/modules/neighbors.html](https://scikit-learn.org/stable/modules/neighbors.html).
- scikit-learn User Guide, *Preprocessing data* (scaling): [scikit-learn.org/stable/modules/preprocessing.html](https://scikit-learn.org/stable/modules/preprocessing.html).
- Khan Academy, *Coordinate plane* and *Distance and midpoint*: [khanacademy.org/math/geometry](https://www.khanacademy.org/math/geometry).
- Matplotlib tutorials, *Pyplot*: [matplotlib.org/stable/tutorials/pyplot.html](https://matplotlib.org/stable/tutorials/pyplot.html).

---

[Back to Algebra](../README.md) · [Course home](../../../README.md) · Next: [Lesson 04 - Exponents and logarithms](../04_Exponents_and_Logarithms/README.md)
