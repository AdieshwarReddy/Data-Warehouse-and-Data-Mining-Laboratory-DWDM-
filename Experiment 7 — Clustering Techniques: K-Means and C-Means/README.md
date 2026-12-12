# Experiment 7: Clustering Techniques

## Aim

To implement K-Means and Fuzzy C-Means
clustering algorithms using Python and
analyze their clustering performance.

## Objectives

- Understand unsupervised learning.
- Understand clustering techniques.
- Implement K-Means clustering.
- Implement Fuzzy C-Means clustering.
- Understand Euclidean distance.
- Understand cluster centroids.
- Analyze hard and soft clustering.
- Determine suitable cluster counts.
- Understand the elbow method.
- Calculate silhouette scores.
- Analyze fuzzy membership values.
- Visualize clustering results.

## Software Requirements

- Python 3.x
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Scikit-fuzzy
- Visual Studio Code

## Theory

Clustering is an unsupervised machine
learning technique used to group similar
data observations into clusters.

Observations within the same cluster
should be relatively similar, while
observations in different clusters
should be relatively dissimilar.

Unlike classification, clustering does
not require predefined target labels
during model training.

## Types of Clustering

1. Partition-based clustering
2. Hierarchical clustering
3. Density-based clustering
4. Grid-based clustering
5. Model-based clustering
6. Fuzzy clustering

## Part A: K-Means Clustering

K-Means is a partition-based clustering
algorithm that divides a dataset into
K non-overlapping clusters.

Each observation is assigned to the
cluster having the nearest centroid.

The algorithm repeatedly updates cluster
assignments and centroids until
convergence or a maximum iteration limit.

## Centroid

A centroid represents the center
of a cluster.

It is calculated as the arithmetic
mean of the observations assigned
to that cluster.

    Centroid = Sum of Cluster Points
               / Number of Cluster Points

## Euclidean Distance

Euclidean distance measures the
straight-line distance between
two numerical observations.

For two-dimensional points:

    d = sqrt((x2-x1)^2 + (y2-y1)^2)

For D-dimensional observations:

    d(x,y) = sqrt(sum((xi-yi)^2))

## Example

Consider two observations:

    A = (2, 3)
    B = (5, 7)

Euclidean distance:

    d(A,B) = sqrt((5-2)^2 + (7-3)^2)

           = sqrt(9 + 16)

           = 5

## K-Means Objective Function

K-Means attempts to minimize the
within-cluster sum of squared distances.

    J = sum over clusters and points
        of ||x_i - c_j||^2

Where:

- x_i is a data observation.
- c_j is its assigned cluster centroid.
- K is the number of clusters.

The objective value is also called
within-cluster sum of squares or inertia.

## K-Means Algorithm

1. Start.
2. Load the dataset.
3. Select the number of clusters K.
4. Initialize K centroids.
5. Calculate the distance between
   observations and centroids.
6. Assign each observation to its
   nearest centroid.
7. Recalculate cluster centroids.
8. Repeat assignment and update steps.
9. Stop when convergence is reached
   or the iteration limit is exceeded.
10. Display cluster assignments.
11. Evaluate clustering performance.
12. Stop.

## K-Means++ Initialization

K-Means++ selects initial centroids
using a distance-based probability
distribution.

It generally provides better
initialization than selecting all
centroids uniformly at random.

It does not guarantee the globally
optimal clustering solution.

## Elbow Method

The elbow method helps identify a
suitable number of clusters.

Procedure:

1. Train K-Means for different K values.
2. Calculate inertia for each K.
3. Plot K against inertia.
4. Identify a point after which
   improvements become comparatively small.

The elbow method is a heuristic.

Some datasets may not have a clearly
identifiable elbow.

## Silhouette Score

The silhouette score measures how
well observations fit their assigned
clusters compared with other clusters.

    s(i) = (b(i) - a(i))
           / max(a(i), b(i))

Where:

- a(i): Mean distance to other
  observations in the same cluster.

- b(i): Smallest mean distance to
  observations in another cluster.

The silhouette coefficient ranges
from -1 to +1.

- Close to +1: Well-separated clusters.
- Close to 0: Overlapping clusters.
- Negative: Possible poor assignment.

## Part B: Fuzzy C-Means Clustering

Fuzzy C-Means is a soft clustering
algorithm in which an observation
can belong to multiple clusters
with different membership degrees.

Each observation has a membership
value between zero and one for
every cluster.

For each observation, the membership
values sum to one.

## Membership Matrix

Consider three clusters:

| Observation | C1 | C2 | C3 |
|-------------|----|----|----|
| X1 | 0.80 | 0.15 | 0.05 |
| X2 | 0.20 | 0.70 | 0.10 |
| X3 | 0.35 | 0.30 | 0.35 |

Observation X1 belongs predominantly
to Cluster 1.

Observation X3 has ambiguous
cluster membership.

Membership degrees are not necessarily
calibrated statistical probabilities.

## Fuzziness Parameter

The fuzziness parameter m controls
the degree of softness in clustering.

    m > 1

A commonly used value is:

    m = 2

As m approaches one, assignments
generally become harder.

Larger values generally produce
more diffuse membership assignments.

## Fuzzy C-Means Objective Function

    J_m = sum over observations and clusters
          of u_ij^m * ||x_i - c_j||^2

Where:

- u_ij = Membership of observation i
         in cluster j.

- m = Fuzziness parameter.

- x_i = Data observation.

- c_j = Cluster centroid.

## Fuzzy Centroid Calculation

    c_j = sum(u_ij^m * x_i)
          / sum(u_ij^m)

The centroid is calculated using
membership-weighted observations.

## Membership Update

For nonzero distances:

    u_ij = 1 /
           sum over clusters k of
           (d_ij / d_ik)^(2/(m-1))

Where:

- d_ij is the distance between
  observation i and centroid j.

Zero-distance cases require special
numerical handling.

## Fuzzy Partition Coefficient

The Fuzzy Partition Coefficient
measures the degree of partition
crispness.

    FPC = sum(u_ij^2) / N

For C clusters:

    1/C <= FPC <= 1

Values closer to one indicate
crisper membership assignments.

FPC alone does not establish that
clusters are meaningful or correct.

## Fuzzy C-Means Algorithm

1. Start.
2. Load the dataset.
3. Standardize numerical features.
4. Select the number of clusters.
5. Select the fuzziness parameter.
6. Initialize the membership matrix.
7. Calculate weighted cluster centroids.
8. Calculate observation-centroid distances.
9. Update membership values.
10. Evaluate the objective function.
11. Repeat until convergence or the
    maximum iteration limit.
12. Assign hard labels using maximum
    membership for evaluation.
13. Calculate the FPC.
14. Visualize membership values.
15. Stop.

## Dataset Description

The Iris dataset is used for both
clustering algorithms.

| Property | Value |
|----------|-------|
| Observations | 150 |
| Numerical features | 4 |
| Known species | 3 |
| Missing values | 0 |

### Features

1. Sepal length
2. Sepal width
3. Petal length
4. Petal width

### Known Species

1. Setosa
2. Versicolor
3. Virginica

Species labels are not used to fit
the clustering algorithms.

They are used only for external
evaluation after clustering.

## Data Standardization

Distance-based clustering can be
affected by differences in feature
scales.

StandardScaler transforms features
using the following formula:

    z = (x - mean) / standard_deviation

Both clustering algorithms operate
on standardized numerical features.

## Principal Component Analysis

PCA is used to reduce the four
standardized features to two
components for visualization.

Clustering is performed using all
four standardized features.

PCA is used only to display the
resulting clusters in two dimensions.

## External Evaluation

### Adjusted Rand Index

ARI measures agreement between two
partitions while adjusting for
agreement expected by chance.

ARI equals one for identical
partitions, regardless of cluster IDs.

Values near zero indicate agreement
similar to chance, and negative
values are possible.

### Normalized Mutual Information

NMI measures shared information
between cluster assignments and
known class labels.

It ranges from zero to one.

Higher values indicate greater
agreement between the partitions.

## K-Means vs Fuzzy C-Means

| Property | K-Means | Fuzzy C-Means |
|----------|---------|---------------|
| Learning | Unsupervised | Unsupervised |
| Assignment | Hard | Soft |
| Membership | One cluster | Multiple clusters |
| Centroid | Arithmetic mean | Weighted mean |
| Ambiguity | Not represented directly | Represented by membership |
| Fuzziness parameter | No | Yes |
| Computation | Generally simpler | Generally more expensive |
| Output | Cluster labels | Membership matrix |

## Complexity Analysis

Let:

- N = Number of observations
- K = Number of clusters
- D = Number of features
- I = Number of iterations

### K-Means

Time complexity per initialization:

    O(I * N * K * D)

Additional working memory depends
on the implementation.

Multiple initializations increase
the total training cost.

### Fuzzy C-Means

Using efficient membership updates:

    O(I * N * K * D)

The membership matrix requires:

    O(N * K)

Some implementations may incur
additional cluster-comparison costs.

## Applications

- Customer segmentation
- Image segmentation
- Document grouping
- Market research
- Pattern recognition
- Medical image analysis
- Anomaly exploration
- Geographic data analysis
- Business intelligence

## Advantages of K-Means

- Simple to implement.
- Computationally efficient.
- Easy to interpret.
- Suitable for compact clusters.
- Scales to relatively large datasets.

## Limitations of K-Means

- Requires the number of clusters.
- Sensitive to feature scaling.
- Sensitive to outliers.
- May converge to a local optimum.
- Performs poorly on some irregular
  cluster shapes.

## Advantages of Fuzzy C-Means

- Represents overlapping clusters.
- Provides membership information.
- Handles ambiguous assignments.
- Supports flexible cluster analysis.

## Limitations of Fuzzy C-Means

- Requires the number of clusters.
- Requires a fuzziness parameter.
- Sensitive to noise and outliers.
- May converge to a local optimum.
- Membership calculations introduce
  additional computational costs.

## Result

K-Means and Fuzzy C-Means clustering
algorithms are implemented using Python.

Cluster assignments, centroids,
membership values, silhouette scores,
external evaluation metrics and
clustering visualizations are generated.

The differences between hard and soft
clustering are demonstrated.

## References

1. Jiawei Han, Micheline Kamber and Jian Pei,
   Data Mining: Concepts and Techniques.

2. Scikit-learn Clustering:
   https://scikit-learn.org/stable/modules/clustering.html

3. Scikit-fuzzy:
   https://scikit-fuzzy.readthedocs.io/

4. J. C. Bezdek,
   Pattern Recognition with Fuzzy Objective
   Function Algorithms, 1981.
