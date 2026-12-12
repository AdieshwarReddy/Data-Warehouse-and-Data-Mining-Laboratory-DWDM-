# Experiment 7: Clustering Techniques - Output

## Experiment Configuration

| Parameter | Value |
|-----------|-------|
| Language | Python |
| Dataset | Iris |
| Observations | 150 |
| Features | 4 |
| Selected clusters | 3 |
| Random state | 42 |
| Standardization | StandardScaler |
| Visualization | PCA |

# Part A: K-Means Clustering

## Euclidean Distance

Input:

    Point A = (2, 3)
    Point B = (5, 7)

Calculation:

    Distance = sqrt((5-2)^2 + (7-3)^2)

Output:

    Euclidean Distance = 5.0

## Dataset Information

    Dataset Shape: (150, 4)

    Total Observations: 150

    Number of Features: 4

## Feature Standardization

Expected output:

    Feature Means:
    [0. 0. 0. 0.]

    Feature Standard Deviations:
    [1. 1. 1. 1.]

Small floating-point differences
may occur.

## K-Means Configuration

    Number of Clusters: 3

    Initialization: k-means++

    Number of Initializations: 20

    Maximum Iterations: 300

    Random State: 42

## Elbow Method Results

| K | Inertia |
|---|---------|
| 1 | 600.000000 |
| 2 | 222.361705 |
| 3 | 139.820496 |
| 4 | 114.092328 |
| 5 | 90.807592 |
| 6 | 80.022188 |
| 7 | 71.033431 |
| 8 | 62.514940 |

## Silhouette Analysis

| K | Silhouette Score |
|---|------------------|
| 2 | 0.581750 |
| 3 | 0.459948 |
| 4 | 0.384471 |
| 5 | 0.345511 |
| 6 | 0.322037 |
| 7 | 0.327694 |
| 8 | 0.341744 |

Highest silhouette score:

    K = 2

Selected demonstration configuration:

    K = 3

Three clusters are used to compare
the clustering results with the
three known Iris species.

The highest silhouette score among
the tested configurations occurs
at K = 2.

## Cluster Distribution

| Cluster | Observations |
|---------|--------------|
| Cluster 0 | 53 |
| Cluster 1 | 50 |
| Cluster 2 | 47 |
| Total | 150 |

Cluster identifiers are arbitrary
and may be permuted across versions.

## Evaluation Metrics

    Algorithm: K-Means

    Clusters: 3

    Inertia: 139.820496

    Silhouette Score: 0.459948

    Adjusted Rand Index: 0.620135

    Normalized Mutual Information:
    0.659487

## Generated Files

    outputs/kmeans/
    ├── iris_dataset.csv
    ├── cluster_count_analysis.csv
    ├── evaluation_metrics.csv
    ├── cluster_sizes.csv
    ├── standardized_centroids.csv
    ├── original_centroids.csv
    ├── cluster_assignments.csv
    ├── species_cluster_table.csv
    ├── elbow_method.png
    ├── silhouette_analysis.png
    ├── kmeans_clusters.png
    ├── silhouette_plot.png
    └── species_cluster_heatmap.png

## Visualizations

### Elbow Method

![Elbow Method](outputs/kmeans/elbow_method.png)

### Silhouette Analysis

![Silhouette Analysis](outputs/kmeans/silhouette_analysis.png)

### K-Means Clusters

![K-Means Clusters](outputs/kmeans/kmeans_clusters.png)

### Silhouette Plot

![Silhouette Plot](outputs/kmeans/silhouette_plot.png)

### Species vs Clusters

![Cluster Heatmap](outputs/kmeans/species_cluster_heatmap.png)

# Part B: Fuzzy C-Means Clustering

## Fuzzy Membership Example

| Observation | Cluster 0 | Cluster 1 | Cluster 2 |
|-------------|-----------|-----------|-----------|
| X1 | 0.80 | 0.15 | 0.05 |
| X2 | 0.20 | 0.70 | 0.10 |
| X3 | 0.35 | 0.30 | 0.35 |

Membership sums:

    X1 = 1.00

    X2 = 1.00

    X3 = 1.00

Observation X3 has ambiguous membership
because two clusters share its
maximum membership value.

## Fuzzy C-Means Configuration

    Number of Clusters: 3

    Fuzziness Parameter: 2.0

    Maximum Iterations: 1000

    Convergence Error: 0.00001

    Random Seed: 42

## Expected Output Structure

    Dataset Shape: (150, 4)

    Membership Matrix Shape: (150, 3)

    Centroid Matrix Shape: (3, 4)

    Number of Cluster Assignments: 150

## Membership Properties

Each observation has three membership
values.

Every membership value is between
zero and one.

The membership values for each
observation sum to one.

## Evaluation Metrics

The following metrics are generated
when the program is executed:

- Number of iterations
- Final objective function value
- Fuzzy Partition Coefficient
- Silhouette score
- Adjusted Rand Index
- Normalized Mutual Information

Actual Fuzzy C-Means metric values
are pending local execution.

## Fuzzy Partition Coefficient

For three clusters, the theoretical
FPC range is:

    0.333333 <= FPC <= 1.0

Higher FPC indicates a crisper
fuzzy partition.

## Fuzziness Parameter Analysis

The following values are compared:

    m = 1.5

    m = 2.0

    m = 2.5

    m = 3.0

The program calculates FPC and mean
maximum membership for each value.

## Generated Files

    outputs/fuzzy_cmeans/
    ├── iris_dataset.csv
    ├── membership_example.csv
    ├── evaluation_metrics.csv
    ├── cluster_sizes.csv
    ├── standardized_centroids.csv
    ├── original_centroids.csv
    ├── membership_matrix.csv
    ├── cluster_assignments.csv
    ├── ambiguous_observations.csv
    ├── objective_history.csv
    ├── cluster_count_analysis.csv
    ├── fuzziness_analysis.csv
    ├── species_cluster_table.csv
    ├── fuzzy_clusters.png
    ├── membership_strength.png
    ├── membership_heatmap.png
    ├── objective_convergence.png
    ├── cluster_count_analysis.png
    ├── fuzziness_analysis.png
    └── species_cluster_heatmap.png

## Visualizations

### Fuzzy Clusters

![Fuzzy Clusters](outputs/fuzzy_cmeans/fuzzy_clusters.png)

### Membership Strength

![Membership Strength](outputs/fuzzy_cmeans/membership_strength.png)

### Membership Matrix

![Membership Matrix](outputs/fuzzy_cmeans/membership_heatmap.png)

### Objective Convergence

![Convergence](outputs/fuzzy_cmeans/objective_convergence.png)

### Cluster Count Analysis

![Cluster Analysis](outputs/fuzzy_cmeans/cluster_count_analysis.png)

### Fuzziness Analysis

![Fuzziness Analysis](outputs/fuzzy_cmeans/fuzziness_analysis.png)

### Species vs Clusters

![Cluster Heatmap](outputs/fuzzy_cmeans/species_cluster_heatmap.png)

# Algorithm Comparison

| Property | K-Means | Fuzzy C-Means |
|----------|---------|---------------|
| Cluster assignment | Hard | Soft |
| Number of clusters | 3 | 3 |
| Observations | 150 | 150 |
| Features | 4 | 4 |
| Membership matrix | Not required | 150 x 3 |
| Fuzziness parameter | Not applicable | 2.0 |
| Silhouette score | 0.459948 | Pending |
| Adjusted Rand Index | 0.620135 | Pending |
| NMI | 0.659487 | Pending |
| FPC | Not applicable | Pending |

# Test Cases

## Test Case 1: Euclidean Distance

Input:

    A = (2, 3)
    B = (5, 7)

Expected output:

    Distance = 5.0

## Test Case 2: Dataset Dimensions

Expected output:

    (150, 4)

## Test Case 3: Standardization

Expected output:

    Mean approximately zero.

    Standard deviation approximately one.

## Test Case 4: K-Means Cluster Count

Expected output:

    Three clusters.

## Test Case 5: K-Means Assignment Count

Expected output:

    150 observations.

## Test Case 6: K-Means Inertia

Expected output:

    Approximately 139.820496.

## Test Case 7: K-Means Silhouette Score

Expected output:

    Approximately 0.459948.

## Test Case 8: Fuzzy Membership Dimensions

Expected output:

    (150, 3)

## Test Case 9: Membership Normalization

Expected output:

    Every observation has total
    membership equal to one.

## Test Case 10: Membership Bounds

Expected output:

    All membership values are
    between zero and one.

## Test Case 11: FPC Bounds

Expected output:

    FPC is between 1/3 and 1.

## Test Case 12: Fuzzy Centroid Dimensions

Expected output:

    (3, 4)

## Test Case 13: Hard Assignment Conversion

Expected output:

    Each observation is assigned
    to a cluster using maximum membership.

## Test Case 14: Objective Function

Expected output:

    All recorded objective values
    are finite.

# Observations

1. K-Means assigns each observation
   to one cluster.

2. Fuzzy C-Means assigns membership
   degrees across multiple clusters.

3. Standardization reduces the effect
   of unequal feature scales.

4. Increasing K reduces K-Means inertia
   in the tested configurations.

5. K = 2 achieves the highest
   silhouette score in this experiment.

6. K = 3 is used for comparison with
   the known Iris species.

7. Fuzzy membership represents
   ambiguous cluster assignments.

8. PCA provides two-dimensional
   visualization of the clusters.

9. ARI and NMI compare cluster
   assignments with known species.

10. Cluster identifiers are arbitrary
    and are not equivalent to class labels.

# Result

K-Means and Fuzzy C-Means clustering
programs are implemented using Python.

The algorithms demonstrate hard and
soft clustering, cluster centroids,
membership values and clustering
evaluation techniques.

# Verification Status

The core K-Means training, cluster
counts, inertia, silhouette scores,
ARI and NMI were execution-tested.

The complete K-Means reporting script
and visualization generation have
not yet been execution-tested.

Scikit-fuzzy was unavailable in the
verification environment.

The Fuzzy C-Means program, numerical
results and built-in assertions must
be verified through local execution.

Generated images must be uploaded
before the Markdown image links work.
