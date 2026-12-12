# Experiment 5: Decision Tree Classification - Output

## Experiment Configuration

| Parameter | Value |
|-----------|-------|
| Language | Python |
| Library | Scikit-learn |
| Dataset | Iris |
| Total samples | 150 |
| Features | 4 |
| Classes | 3 |
| Training samples | 120 |
| Testing samples | 30 |
| Random state | 42 |
| Cross-validation | 5-fold stratified |

## Entropy and Gini Impurity

Parent class distribution:

    Class A = 6
    Class B = 4

Left child:

    Class A = 5
    Class B = 0

Right child:

    Class A = 1
    Class B = 4

Expected output:

    Parent Entropy: 0.970951
    Parent Gini: 0.480000

    Weighted Child Entropy: 0.360964
    Weighted Child Gini: 0.160000

    Information Gain: 0.609987
    Gini Reduction: 0.320000

## Dataset Information

    Dataset Shape: (150, 4)

    Total Samples: 150
    Features: 4
    Classes: 3

## Class Distribution

| Species | Samples |
|---------|---------|
| Setosa | 50 |
| Versicolor | 50 |
| Virginica | 50 |

## Training and Testing

    Training Samples: 120
    Testing Samples: 30

    Training Class Distribution:
    [40 40 40]

    Testing Class Distribution:
    [10 10 10]

## Model 1: Gini Decision Tree

    Criterion: gini

    Tree Depth: 5
    Leaf Nodes: 8
    Total Nodes: 15

    Training Accuracy: 1.0000
    Testing Accuracy: 0.9333

    Macro Precision: 0.9333
    Macro Recall: 0.9333
    Macro F1: 0.9333

### Confusion Matrix

    [[10  0  0]
     [ 0  9  1]
     [ 0  1  9]]

Correct predictions:

    28

Incorrect predictions:

    2

### Classification Report

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| Setosa | 1.00 | 1.00 | 1.00 | 10 |
| Versicolor | 0.90 | 0.90 | 0.90 | 10 |
| Virginica | 0.90 | 0.90 | 0.90 | 10 |
| Macro average | 0.93 | 0.93 | 0.93 | 30 |

## Model 2: Entropy Decision Tree

    Criterion: entropy

    Tree Depth: 5
    Leaf Nodes: 8
    Total Nodes: 15

    Training Accuracy: 1.0000
    Testing Accuracy: 0.9333

    Macro Precision: 0.9333
    Macro Recall: 0.9333
    Macro F1: 0.9333

### Confusion Matrix

    [[10  0  0]
     [ 0  9  1]
     [ 0  1  9]]

Correct predictions:

    28

Incorrect predictions:

    2

## Maximum Depth Analysis

Five-fold stratified cross-validation
is performed on the training dataset.

| Maximum Depth | Mean CV Accuracy |
|---------------|------------------|
| 1 | 0.6667 |
| 2 | 0.9417 |
| 3 | 0.9583 |
| 4 | 0.9417 |
| 5 | 0.9500 |
| 6 | 0.9500 |
| 7 | 0.9500 |
| 8 | 0.9500 |
| 9 | 0.9500 |
| 10 | 0.9500 |

Selected maximum depth:

    3

Highest mean cross-validation accuracy:

    95.83%

## Model 3: Selected-Depth Decision Tree

    Criterion: gini

    Maximum Depth: 3

    Testing Accuracy: 0.9667

### Confusion Matrix

    [[10  0  0]
     [ 0  9  1]
     [ 0  0 10]]

Correct predictions:

    29

Incorrect predictions:

    1

## Model Comparison

| Model | Testing Accuracy | Correct | Incorrect |
|-------|------------------|---------|-----------|
| Gini | 93.33% | 28 | 2 |
| Entropy | 93.33% | 28 | 2 |
| Selected Depth | 96.67% | 29 | 1 |

## Feature Importance

### Gini Model

| Feature | Importance |
|---------|------------|
| Sepal length | 0.006250 |
| Sepal width | 0.029167 |
| Petal length | 0.558568 |
| Petal width | 0.406015 |

### Entropy Model

| Feature | Importance |
|---------|------------|
| Sepal length | 0.006546 |
| Sepal width | 0.025000 |
| Petal length | 0.664888 |
| Petal width | 0.303565 |

Petal length has the highest
importance in both unrestricted trees.

## Sample Classification

Input:

    Sepal Length = 5.1
    Sepal Width  = 3.5
    Petal Length = 1.4
    Petal Width  = 0.2

Expected output:

    Predicted Species: Setosa

This sample is used to demonstrate
prediction syntax and interpretation.

## Generated Output Files

    outputs/
    ├── iris_dataset.csv
    ├── dataset_statistics.csv
    ├── impurity_calculations.csv
    ├── depth_comparison.csv
    ├── model_comparison.csv
    ├── feature_importance.csv
    ├── test_predictions.csv
    ├── sample_predictions.csv
    ├── gini_report.txt
    ├── entropy_report.txt
    ├── selected_depth_report.txt
    ├── gini_rules.txt
    ├── entropy_rules.txt
    ├── selected_depth_rules.txt
    ├── gini_confusion_matrix.csv
    ├── entropy_confusion_matrix.csv
    ├── selected_depth_confusion_matrix.csv
    ├── gini_confusion_matrix.png
    ├── entropy_confusion_matrix.png
    ├── selected_depth_confusion_matrix.png
    ├── gini_tree.png
    ├── entropy_tree.png
    ├── selected_depth_tree.png
    ├── iris_distribution.png
    ├── feature_importance.png
    ├── depth_analysis.png
    └── model_comparison.png

## Visualizations

### Iris Dataset

![Iris Distribution](outputs/iris_distribution.png)

### Gini Decision Tree

![Gini Tree](outputs/gini_tree.png)

### Entropy Decision Tree

![Entropy Tree](outputs/entropy_tree.png)

### Selected-Depth Decision Tree

![Selected Tree](outputs/selected_depth_tree.png)

### Gini Confusion Matrix

![Gini Matrix](outputs/gini_confusion_matrix.png)

### Entropy Confusion Matrix

![Entropy Matrix](outputs/entropy_confusion_matrix.png)

### Selected-Depth Confusion Matrix

![Selected Matrix](outputs/selected_depth_confusion_matrix.png)

### Feature Importance

![Feature Importance](outputs/feature_importance.png)

### Depth Analysis

![Depth Analysis](outputs/depth_analysis.png)

### Model Comparison

![Model Comparison](outputs/model_comparison.png)

Images become available after executing
the program and uploading generated files.

## Test Cases

### Test Case 1: Pure Node Entropy

Input:

    [10, 0]

Expected output:

    Entropy = 0

### Test Case 2: Balanced Node Entropy

Input:

    [5, 5]

Expected output:

    Entropy = 1

### Test Case 3: Balanced Node Gini

Input:

    [5, 5]

Expected output:

    Gini = 0.5

### Test Case 4: Parent Gini

Input:

    [6, 4]

Expected output:

    Gini = 0.48

### Test Case 5: Dataset Dimensions

Expected output:

    (150, 4)

### Test Case 6: Train-Test Split

Expected output:

    Training Samples = 120
    Testing Samples = 30

### Test Case 7: Gini Classification

Expected output:

    Testing Accuracy = 93.33%

### Test Case 8: Entropy Classification

Expected output:

    Testing Accuracy = 93.33%

### Test Case 9: Depth Selection

Expected output:

    Selected Maximum Depth = 3

### Test Case 10: Selected Model Evaluation

Expected output:

    Testing Accuracy = 96.67%

### Test Case 11: Sample Prediction

Input:

    [5.1, 3.5, 1.4, 0.2]

Expected output:

    Setosa

### Test Case 12: Probability Verification

Expected output:

    Predicted class probabilities
    sum to one for every test sample.

## Observations

1. Decision trees perform classification
   using hierarchical decision rules.

2. Entropy and Gini impurity measure
   the impurity of a node.

3. Both unrestricted models achieved
   identical test accuracy in this experiment.

4. Unrestricted models achieved 100 percent
   training accuracy but lower test accuracy.

5. Cross-validation selected a maximum
   depth of three.

6. The selected-depth model achieved
   96.67 percent test accuracy.

7. Petal measurements contributed more
   to the fitted models than sepal measurements.

8. Decision trees do not generally
   require feature scaling.

9. Decision tree visualizations improve
   model interpretability.

10. Results depend on the dataset,
    data split and library implementation.

## Result

Decision tree classification is implemented
using Python and Scikit-learn.

Gini and entropy-based classifiers are
trained and compared.

The effect of maximum tree depth is
analyzed using stratified cross-validation.

Classification performance is evaluated
using accuracy, precision, recall,
F1-score and confusion matrices.

## Verification Status

The core model training, cross-validation,
test accuracy, confusion matrices and
unrestricted-model feature importance
were independently verified.

The complete reporting and visualization
script must still be executed before
academic submission.

Results may vary across library versions.
