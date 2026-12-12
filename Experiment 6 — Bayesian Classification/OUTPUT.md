# Experiment 6: Bayesian Classification - Output

## Experiment Configuration

| Parameter | Value |
|-----------|-------|
| Programming language | Python |
| Dataset | Wine |
| Algorithm | Gaussian Naive Bayes |
| Total samples | 178 |
| Input features | 13 |
| Classes | 3 |
| Training samples | 142 |
| Testing samples | 36 |
| Random state | 42 |
| Variance smoothing | 1e-9 |

## Bayes' Theorem Demonstration

Given:

    P(Spam) = 0.4
    P(Not Spam) = 0.6

    P(Offer|Spam) = 0.7
    P(Offer|Not Spam) = 0.1

Output:

    Evidence = 0.340000

    Posterior Probability of Spam:
    0.823529

    Posterior Probability of Not Spam:
    0.176471

    Predicted Class: Spam

## Dataset Information

    Dataset Shape: (178, 13)

    Total Samples: 178

    Input Features: 13

    Classes: 3

## Class Distribution

| Class | Total Samples |
|-------|---------------|
| Class 0 | 59 |
| Class 1 | 71 |
| Class 2 | 48 |
| Total | 178 |

## Training and Testing

    Training Samples: 142

    Testing Samples: 36

    Training Class Distribution:
    [47 57 38]

    Testing Class Distribution:
    [12 14 10]

## Prior Probabilities

| Class | Prior Probability |
|-------|-------------------|
| Class 0 | 0.330986 |
| Class 1 | 0.401408 |
| Class 2 | 0.267606 |

Sum of prior probabilities:

    1.000000

## Model 1: Gaussian Naive Bayes From Scratch

Expected output based on the
reference implementation:

    Training Accuracy: 0.978873

    Testing Accuracy: 0.972222

    Correct Predictions: 35

    Incorrect Predictions: 1

The scratch implementation must be
executed to confirm these results.

## Model 2: Scikit-learn GaussianNB

Verified reference model output:

    Training Accuracy: 0.978873

    Testing Accuracy: 0.972222

    Correct Predictions: 35

    Incorrect Predictions: 1

## Confusion Matrix

Reference model:

    [[12  0  0]
     [ 1 13  0]
     [ 0  0 10]]

Interpretation:

- All 12 Class 0 samples were
  classified correctly.

- 13 of 14 Class 1 samples were
  classified correctly.

- One Class 1 sample was incorrectly
  classified as Class 0.

- All 10 Class 2 samples were
  classified correctly.

## Classification Report

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| Class 0 | 0.92 | 1.00 | 0.96 | 12 |
| Class 1 | 1.00 | 0.93 | 0.96 | 14 |
| Class 2 | 1.00 | 1.00 | 1.00 | 10 |
| Macro average | 0.97 | 0.98 | 0.97 | 36 |
| Weighted average | 0.97 | 0.97 | 0.97 | 36 |

Overall accuracy:

    35 / 36 = 0.972222

    Accuracy = 97.22%

## Model Comparison

| Model | Training Accuracy | Testing Accuracy | Status |
|-------|-------------------|------------------|--------|
| Scratch Gaussian NB | 97.89% | 97.22% | Expected |
| Scikit-learn GaussianNB | 97.89% | 97.22% | Verified |

Both implementations use the same
Gaussian probability model and
variance smoothing configuration.

## Sample Classification

Input:

    Alcohol = 14.23
    Malic Acid = 1.71
    Ash = 2.43
    Alcalinity of Ash = 15.60
    Magnesium = 127
    Total Phenols = 2.80
    Flavanoids = 3.06
    Nonflavanoid Phenols = 0.28
    Proanthocyanins = 2.29
    Color Intensity = 5.64
    Hue = 1.04
    OD280/OD315 = 3.92
    Proline = 1065

Reference model output:

    Predicted Class: Class 0

Approximate posterior probabilities:

    Class 0: 1.0000000000
    Class 1: 7.02414416e-11
    Class 2: 7.81241317e-38

The displayed Class 0 probability
is rounded.

The sample is taken from the dataset
and is not independent external data.

## Generated Output Files

    outputs/
    ├── bayes_theorem_example.csv
    ├── wine_dataset.csv
    ├── dataset_statistics.csv
    ├── model_parameters.csv
    ├── scratch_report.txt
    ├── scikit_learn_report.txt
    ├── scratch_confusion_matrix.csv
    ├── scikit_learn_confusion_matrix.csv
    ├── scratch_confusion_matrix.png
    ├── scikit_learn_confusion_matrix.png
    ├── class_distribution.png
    ├── feature_distribution.png
    ├── prior_probabilities.png
    ├── model_comparison.csv
    ├── model_comparison.png
    ├── test_predictions.csv
    ├── sample_predictions.csv
    └── posterior_probabilities.png

## Visualizations

### Class Distribution

![Class Distribution](outputs/class_distribution.png)

### Feature Distribution

![Feature Distribution](outputs/feature_distribution.png)

### Prior Probabilities

![Prior Probabilities](outputs/prior_probabilities.png)

### Scratch Model Confusion Matrix

![Scratch Matrix](outputs/scratch_confusion_matrix.png)

### Scikit-learn Confusion Matrix

![Scikit-learn Matrix](outputs/scikit_learn_confusion_matrix.png)

### Model Comparison

![Model Comparison](outputs/model_comparison.png)

### Posterior Probabilities

![Posterior Probabilities](outputs/posterior_probabilities.png)

Images become available after executing
the program and uploading generated files.

## Test Cases

### Test Case 1: Bayes' Theorem

Input:

    P(Spam) = 0.4
    P(Offer|Spam) = 0.7
    P(Offer|Not Spam) = 0.1

Expected output:

    P(Spam|Offer) = 0.823529

### Test Case 2: Dataset Dimensions

Expected output:

    (178, 13)

### Test Case 3: Train-Test Split

Expected output:

    Training Samples = 142
    Testing Samples = 36

### Test Case 4: Prior Probability

Input:

    Class 0 Samples = 47
    Total Training Samples = 142

Expected output:

    Prior = 0.330986

### Test Case 5: Prior Normalization

Expected output:

    Sum of Prior Probabilities = 1

### Test Case 6: Reference Model Accuracy

Expected output:

    Accuracy = 97.22%

### Test Case 7: Scratch Model Accuracy

Expected output:

    Accuracy = 97.22%

### Test Case 8: Prediction Comparison

Expected output:

    Scratch and Scikit-learn
    predictions match.

### Test Case 9: Posterior Normalization

Expected output:

    Sum of posterior probabilities
    equals one for each sample.

### Test Case 10: Invalid Input Dimensions

Expected output:

    ValueError: Invalid input dimensions.

### Test Case 11: Prediction Before Training

Expected output:

    ValueError: Model must be trained first.

### Test Case 12: Sample Prediction

Expected output:

    Predicted Class: Class 0

## Observations

1. Bayesian classification uses
   probability-based decision making.

2. Prior probabilities are estimated
   from training class frequencies.

3. Gaussian Naive Bayes models
   continuous features using
   class-specific Gaussian distributions.

4. Logarithmic calculations reduce
   numerical underflow.

5. Variance smoothing improves
   numerical stability.

6. The reference classifier achieved
   97.22 percent test accuracy.

7. Only one test observation was
   incorrectly classified.

8. Conditional independence simplifies
   the classification process.

9. High posterior probability does
   not guarantee a correct prediction.

10. The scratch implementation is
    expected to match Scikit-learn
    when both use equivalent formulas.

## Result

Bayesian classification is implemented
using Gaussian Naive Bayes.

Bayes' theorem, prior probabilities,
Gaussian likelihoods and posterior
probabilities are demonstrated.

Classification performance is evaluated
using accuracy, precision, recall,
F1-score and confusion matrices.

## Verification Status

The reference Scikit-learn model was
execution-tested using the specified
dataset and random state.

The complete scratch implementation,
reporting script, generated images and
built-in assertions must still be
execution-tested before submission.
