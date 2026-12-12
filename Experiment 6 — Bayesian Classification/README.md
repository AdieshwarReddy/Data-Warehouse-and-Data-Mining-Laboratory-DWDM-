# Experiment 6: Bayesian Classification

## Aim

To implement Bayesian classification using
the Gaussian Naive Bayes algorithm and
evaluate its classification performance.

## Objectives

- Understand Bayes' theorem.
- Understand conditional probability.
- Calculate prior probabilities.
- Understand likelihood and posterior probability.
- Implement Gaussian Naive Bayes.
- Compare manual and library implementations.
- Evaluate classification performance.
- Generate confusion matrices.
- Predict the class of sample data.

## Software Requirements

- Python 3.x
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Visual Studio Code

## Theory

Bayesian classification is a statistical
classification approach based on Bayes' theorem.

It predicts the class of an observation
using probabilities calculated from
available evidence and training data.

Naive Bayes is a supervised learning
algorithm that assumes input features
are conditionally independent given
the target class.

## Bayes' Theorem

    P(C|X) = P(X|C) * P(C) / P(X)

Where:

- P(C|X): Posterior probability
- P(X|C): Likelihood
- P(C): Prior probability
- P(X): Evidence

## Prior Probability

The probability of a class before
considering the observed features.

    P(C) = Number of samples in class C
           / Total training samples

## Likelihood

The probability or probability density
of observing the features given
a particular class.

## Posterior Probability

The probability of a class after
considering the observed evidence.

## Evidence

The overall probability or probability
density of observing the input features.

## Conditional Independence

Naive Bayes assumes that features are
independent of one another when the
target class is known.

Therefore:

    P(X|C) = P(x1|C) * P(x2|C)
             * ... * P(xn|C)

The assumption simplifies probability
calculations considerably.

## Classification Rule

The predicted class is the class
having the highest posterior probability.

    Predicted Class =
        argmax[P(C) * Product(P(xi|C))]

The evidence term is identical for
all classes and can be omitted when
selecting the most probable class.

## Types of Naive Bayes

### Gaussian Naive Bayes

Used primarily for continuous numerical
features modeled using Gaussian distributions.

### Multinomial Naive Bayes

Commonly used for nonnegative count
features, such as word frequencies.

### Bernoulli Naive Bayes

Used for binary-valued features,
such as word presence or absence.

### Categorical Naive Bayes

Used for discrete categorical features.

## Gaussian Naive Bayes

Gaussian Naive Bayes assumes that each
feature follows a normal distribution
within each target class.

The Gaussian probability density is:

    P(x|C) = 1 / sqrt(2*pi*variance)
             * exp(-(x-mean)^2
                   / (2*variance))

Where:

- x = Observed feature value
- mean = Class-specific feature mean
- variance = Class-specific feature variance

## Log Probability

Multiplying many small probabilities
can cause numerical underflow.

Therefore, calculations are performed
using logarithms.

    Log Score(C) = log(P(C))
                   + sum(log(P(xi|C)))

The class having the highest log score
is selected.

## Variance Smoothing

A feature may have zero or extremely
small variance within a class.

A small positive value is added to
the estimated variances to improve
numerical stability.

## Manual Bayes' Theorem Example

Consider an email classification problem.

Given:

    P(Spam) = 0.4

    P(Not Spam) = 0.6

    P(Offer|Spam) = 0.7

    P(Offer|Not Spam) = 0.1

Calculate the probability that an email
is spam when it contains the word Offer.

    P(Offer) = (0.7 * 0.4)
               + (0.1 * 0.6)

             = 0.34

    P(Spam|Offer) = (0.7 * 0.4) / 0.34

                  = 0.823529

    P(Not Spam|Offer) = 0.176471

Since the posterior probability of
Spam is higher, the email is
classified as Spam.

## Dataset Description

The Wine recognition dataset contains
chemical measurements of wines derived
from three different cultivars.

The dataset is available directly
through Scikit-learn.

## Dataset Statistics

| Property | Value |
|----------|-------|
| Total samples | 178 |
| Input features | 13 |
| Target classes | 3 |
| Class 0 samples | 59 |
| Class 1 samples | 71 |
| Class 2 samples | 48 |
| Missing values | 0 |

## Dataset Features

1. Alcohol
2. Malic acid
3. Ash
4. Alcalinity of ash
5. Magnesium
6. Total phenols
7. Flavanoids
8. Nonflavanoid phenols
9. Proanthocyanins
10. Color intensity
11. Hue
12. OD280/OD315 of diluted wines
13. Proline

## Data Preprocessing

- Load the Wine dataset.
- Inspect dataset dimensions.
- Check missing values.
- Separate input features and target labels.
- Perform stratified train-test splitting.

Feature standardization is not required
for this Gaussian Naive Bayes demonstration.

## Experiment Configuration

| Parameter | Value |
|-----------|-------|
| Dataset | Wine |
| Training proportion | Approximately 80% |
| Testing proportion | Approximately 20% |
| Training samples | 142 |
| Testing samples | 36 |
| Random state | 42 |
| Algorithm | Gaussian Naive Bayes |
| Variance smoothing | 1e-9 |

## Model Implementations

### Model 1: Gaussian Naive Bayes From Scratch

The following operations are implemented
manually using NumPy:

- Class prior calculation
- Class-specific mean calculation
- Class-specific variance calculation
- Gaussian log-likelihood calculation
- Posterior probability normalization
- Class prediction

### Model 2: Scikit-learn Gaussian Naive Bayes

The GaussianNB classifier is used as
a reference implementation.

Both models use identical training
and testing datasets.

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

A table comparing actual class labels
with predicted class labels.

### Macro Average

The unweighted average of the metric
calculated separately for each class.

## Algorithm

1. Start.
2. Import required libraries.
3. Demonstrate Bayes' theorem.
4. Load the Wine dataset.
5. Inspect dataset information.
6. Separate features and target labels.
7. Perform stratified train-test splitting.
8. Identify unique target classes.
9. Calculate class prior probabilities.
10. Calculate class-specific feature means.
11. Calculate class-specific feature variances.
12. Apply variance smoothing.
13. Calculate Gaussian log-likelihoods.
14. Calculate joint log probabilities.
15. Normalize posterior probabilities.
16. Select the class with maximum probability.
17. Train Scikit-learn GaussianNB.
18. Predict test class labels.
19. Compare both implementations.
20. Calculate classification metrics.
21. Generate confusion matrices.
22. Predict a sample observation.
23. Export results.
24. Stop.

## Pseudocode

    TRAIN_NAIVE_BAYES(X, y):

        Classes = Unique(y)

        for each Class C:

            X_C = Samples belonging to C

            Prior[C] = Count(X_C) / Count(X)

            Mean[C] = FeatureMeans(X_C)

            Variance[C] = FeatureVariances(X_C)

            Variance[C] += Smoothing

        return Prior, Mean, Variance

    PREDICT(X):

        for each Sample:

            for each Class C:

                Score[C] = log(Prior[C])

                for each Feature i:

                    Score[C] += GaussianLogDensity(
                        Sample[i],
                        Mean[C][i],
                        Variance[C][i]
                    )

            Prediction = ClassWithMaximumScore

        return Predictions

## Complexity Analysis

Let:

- N = Number of training samples
- D = Number of features
- C = Number of classes
- M = Number of testing samples

For this implementation:

Training time complexity:

    O(N * D + C * N)

Prediction time complexity:

    O(M * C * D)

Model parameter storage:

    O(C * D)

The vectorized prediction implementation
also uses temporary arrays for the
sample-class-feature calculations.

## Applications

- Email spam detection
- Document classification
- Sentiment analysis
- Customer classification
- Fraud detection
- Medical decision support
- Pattern recognition
- Business intelligence

## Advantages

- Simple and computationally efficient.
- Supports multiclass classification.
- Provides probabilistic predictions.
- Requires relatively little training data.
- Suitable for many high-dimensional tasks.

## Limitations

- Conditional independence assumption
  may not hold in real datasets.
- Gaussian distribution assumptions
  may be inappropriate for some features.
- Correlated features may distort probabilities.
- Predicted probabilities may be poorly calibrated.
- Performance depends on data quality.

## Result

Bayesian classification is implemented
using Gaussian Naive Bayes.

A NumPy-based implementation is compared
with Scikit-learn GaussianNB.

Prior probabilities, Gaussian likelihoods,
posterior probabilities, classification
metrics and confusion matrices are
demonstrated.

## References

1. Jiawei Han, Micheline Kamber and Jian Pei,
   Data Mining: Concepts and Techniques.

2. Scikit-learn Naive Bayes:
   https://scikit-learn.org/stable/modules/naive_bayes.html

3. Wine Dataset:
   https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html
