# Experiment 5: Classification Using Decision Trees

## Aim

To implement decision tree classification
using Python and evaluate its performance
using classification metrics.

## Objectives

- Understand supervised learning.
- Understand decision tree classification.
- Study entropy and information gain.
- Understand Gini impurity.
- Train decision tree classifiers.
- Compare different splitting criteria.
- Analyze the effect of tree depth.
- Evaluate classification performance.
- Visualize decision trees.
- Predict the class of sample data.

## Software Requirements

- Python 3.x
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Visual Studio Code

## Theory

A decision tree is a supervised machine
learning algorithm used for classification
and regression.

It represents decisions using a hierarchical
tree structure.

The algorithm recursively divides the dataset
into smaller subsets based on feature values.

The objective is to create subsets containing
samples belonging predominantly to the same
class.

## Components of a Decision Tree

### Root Node

The topmost node representing the entire
training dataset.

### Internal Node

A node representing a decision based on
a feature and a splitting condition.

### Branch

A connection representing the outcome
of a decision.

### Leaf Node

A terminal node representing the predicted
class or class distribution.

### Splitting

The process of dividing a dataset into
smaller subsets.

### Pruning

The process of reducing unnecessary tree
complexity to improve generalization.

## Decision Tree Example

    Petal Length <= 2.45?
           /           \
         Yes            No
          |              |
       Setosa       Further Split
                       /     \
                 Versicolor  Virginica

This is an illustrative decision tree.
The actual splitting conditions are
determined during model training.

## Entropy

Entropy measures the uncertainty or
impurity of a dataset.

    H(S) = -sum(p_i * log2(p_i))

Where:

- S is the dataset.
- p_i is the proportion of class i.

A pure node has entropy equal to zero.

For a binary classification problem,
maximum entropy is one when both
classes are equally represented.

For K equally represented classes,
maximum entropy is log2(K).

## Information Gain

Information gain measures the reduction
in entropy obtained after splitting
a dataset.

    IG = H(Parent)
         - sum((N_child / N_parent)
               * H(Child))

A split producing greater information
gain reduces uncertainty more effectively.

## Gini Impurity

Gini impurity measures the probability
of incorrect labeling when labels are
assigned randomly according to the
class distribution.

    Gini(S) = 1 - sum(p_i^2)

A pure node has Gini impurity equal to zero.

For two equally represented classes,
Gini impurity is 0.5.

For K equally represented classes,
maximum Gini impurity is:

    1 - 1/K

## Gini Impurity Reduction

    Gini Reduction = Gini(Parent)
                     - Weighted Gini(Children)

A decision tree selects splits that
produce greater impurity reduction.

## Example Calculation

Consider a dataset containing ten samples:

- Class A: 6 samples
- Class B: 4 samples

Class probabilities:

    P(A) = 6/10 = 0.6

    P(B) = 4/10 = 0.4

Entropy:

    H(S) = -(0.6 * log2(0.6)
             + 0.4 * log2(0.4))

         = 0.97095

Gini impurity:

    Gini(S) = 1 - (0.6^2 + 0.4^2)

            = 0.48

Suppose a split produces:

- Left child: 5 samples of Class A
- Right child: 1 Class A and 4 Class B

Weighted child entropy:

    = (5/10 * 0)
      + (5/10 * 0.721928)

    = 0.360964

Information gain:

    = 0.970951 - 0.360964

    = 0.609987

Weighted child Gini impurity:

    = (5/10 * 0)
      + (5/10 * 0.32)

    = 0.16

Gini reduction:

    = 0.48 - 0.16

    = 0.32

## Decision Tree Algorithms

### ID3

Iterative Dichotomiser 3 uses entropy
and information gain to select splits.

### C4.5

An extension of ID3 that supports
continuous attributes and uses gain ratio.

### CART

Classification and Regression Trees
constructs binary decision trees.

CART commonly uses Gini impurity for
classification and squared-error criteria
for regression.

Scikit-learn implements an optimized
CART-style binary decision tree.

Selecting criterion="entropy" does not
make the implementation identical to ID3.

## Dataset Description

The Iris dataset contains measurements
of three species of Iris flowers.

### Features

1. Sepal Length
2. Sepal Width
3. Petal Length
4. Petal Width

All measurements are expressed in centimeters.

### Target Classes

| Class ID | Species |
|----------|---------|
| 0 | Iris Setosa |
| 1 | Iris Versicolor |
| 2 | Iris Virginica |

### Dataset Statistics

| Property | Value |
|----------|-------|
| Total samples | 150 |
| Input features | 4 |
| Target classes | 3 |
| Samples per class | 50 |
| Missing values | 0 |

## Data Preprocessing

- Load the Iris dataset.
- Convert the dataset into a DataFrame.
- Inspect features and target classes.
- Check for missing values.
- Perform stratified train-test splitting.

Feature scaling is generally unnecessary
for standard decision tree classifiers
because their splits depend on feature
thresholds rather than distances.

## Training and Testing

The dataset is divided into:

- Training data: 80 percent
- Testing data: 20 percent

A stratified split preserves the class
distribution in both subsets.

Random state 42 is used for reproducibility.

## Model Configuration

Two decision tree models are trained.

| Parameter | Model 1 | Model 2 |
|-----------|---------|---------|
| Criterion | Gini | Entropy |
| Splitter | Best | Best |
| Maximum depth | None | None |
| Random state | 42 | 42 |

Both models use the same training and
testing datasets for comparison.

## Evaluation Metrics

### Accuracy

    Accuracy = Correct Predictions
               / Total Predictions

### Precision

    Precision = TP / (TP + FP)

### Recall

    Recall = TP / (TP + FN)

### F1-Score

    F1 = 2 * Precision * Recall
         / (Precision + Recall)

### Confusion Matrix

A confusion matrix compares actual
class labels with predicted class labels.

For multiclass classification, each
class can be evaluated individually.

### Macro Average

The unweighted average of a metric
calculated independently for each class.

## Overfitting

Overfitting occurs when a model learns
training-specific patterns and noise
that do not generalize to unseen data.

An unrestricted decision tree can
become excessively complex.

## Underfitting

Underfitting occurs when a model is
too simple to capture important patterns.

A decision tree with very small maximum
depth may underfit the dataset.

## Controlling Tree Complexity

Important hyperparameters include:

- max_depth
- min_samples_split
- min_samples_leaf
- max_leaf_nodes
- max_features
- ccp_alpha

## Cross-Validation

Five-fold stratified cross-validation
is performed on the training dataset
to analyze different maximum depths.

The best depth is selected using mean
cross-validation accuracy.

The test dataset is not used for
hyperparameter selection.

## Feature Importance

Decision trees calculate feature
importance using weighted impurity
reductions attributed to each feature.

Feature importance indicates how much
a feature contributes to the fitted tree.

It does not establish causation and may
be biased toward certain feature types.

## Algorithm

1. Start.
2. Import required libraries.
3. Load the Iris dataset.
4. Inspect dataset information.
5. Separate features and target labels.
6. Perform stratified train-test splitting.
7. Create a Gini-based decision tree.
8. Train the Gini model.
9. Create an entropy-based decision tree.
10. Train the entropy model.
11. Predict test class labels.
12. Calculate evaluation metrics.
13. Generate confusion matrices.
14. Compare both splitting criteria.
15. Analyze maximum depth using cross-validation.
16. Train the selected depth configuration.
17. Evaluate the selected model.
18. Calculate feature importance.
19. Visualize trained decision trees.
20. Predict the class of sample input.
21. Export results.
22. Stop.

## Pseudocode

    DECISION_TREE_CLASSIFICATION:

        Load Iris Dataset

        X = Input Features

        y = Target Labels

        Split X and y into Training and Test Sets

        for Criterion in [Gini, Entropy]:

            Model = DecisionTree(Criterion)

            Model.fit(X_train, y_train)

            Predictions = Model.predict(X_test)

            Calculate Accuracy

            Calculate Precision, Recall and F1

            Generate Confusion Matrix

        for Depth in CandidateDepths:

            Perform CrossValidation on Training Data

        Select Best Depth

        Train Selected Model

        Evaluate Selected Model on Test Data

        Visualize Trees

        Export Results

## Complexity Analysis

Let:

- N = Number of training samples
- D = Number of input features
- H = Tree depth
- T = Number of tree nodes

Training complexity depends on the
split-search implementation and the
balance of the resulting tree.

A commonly cited approximate training
complexity for efficient balanced-tree
construction is:

    O(D * N * log N)

Highly unbalanced trees and repeated
sorting can increase training costs.

Prediction for one sample:

    O(H)

Prediction for M samples:

    O(M * H)

Model storage:

    O(T)

## Applications

- Customer classification
- Credit risk assessment
- Fraud detection
- Customer churn prediction
- Medical decision support
- Manufacturing quality analysis
- Educational performance analysis
- Business intelligence

## Advantages

- Easy to understand and visualize.
- Supports nonlinear decision boundaries.
- Generally does not require feature scaling.
- Supports multiclass classification.
- Provides feature importance estimates.
- Produces interpretable decision rules.

## Limitations

- Susceptible to overfitting.
- Sensitive to changes in training data.
- Greedy splitting may not produce
  a globally optimal tree.
- Individual trees can have high variance.
- Impurity-based feature importance
  can be biased.

## Result

Decision tree classification is implemented
using Python and Scikit-learn.

Gini and entropy-based decision trees
are trained and compared using accuracy,
precision, recall, F1-score and confusion
matrices.

Tree depth is analyzed using cross-validation,
and trained decision trees are visualized.

## References

1. Jiawei Han, Micheline Kamber and Jian Pei,
   Data Mining: Concepts and Techniques.

2. Scikit-learn Decision Trees:
   https://scikit-learn.org/stable/modules/tree.html

3. Iris Dataset:
   https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html
