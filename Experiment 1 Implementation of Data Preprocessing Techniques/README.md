# Experiment 1: Data Preprocessing Techniques

## Aim

To implement various data preprocessing
techniques using Python and prepare raw
data for data mining and machine learning.

## Objectives

- Identify missing values.
- Remove duplicate records.
- Handle missing numerical values.
- Handle missing categorical values.
- Detect and treat outliers.
- Perform normalization.
- Perform standardization.
- Encode categorical variables.
- Perform data discretization.
- Generate a clean and transformed dataset.

## Software Requirements

- Python 3.x
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Theory

Real-world datasets may contain missing
values, duplicate records, inconsistent
formats, noisy observations and outliers.

Data preprocessing improves data quality
and prepares datasets for meaningful
analysis and machine learning.

## Data Preprocessing Techniques

### 1. Data Cleaning

Data cleaning identifies and handles
incorrect, incomplete, inconsistent
or duplicate observations.

Common operations:

- Missing value treatment
- Duplicate removal
- Outlier treatment
- Data format correction
- Noise reduction

### 2. Data Integration

Combining data from multiple sources
into a consistent dataset.

Examples:

- Combining database tables
- Merging CSV files
- Integrating organizational datasets

### 3. Data Transformation

Converting data into a suitable format
for analysis.

Examples:

- Normalization
- Standardization
- Categorical encoding
- Aggregation

### 4. Data Reduction

Reducing data size or dimensionality
while preserving useful information.

Examples:

- Feature selection
- Principal Component Analysis
- Sampling
- Aggregation

### 5. Data Discretization

Converting continuous numerical values
into discrete categories or intervals.

Example:

    Marks below 60    -> Low
    Marks 60 to 79    -> Medium
    Marks 80 and above -> High

## Missing Value Handling

### Mean Imputation

Replace missing numerical values
with the arithmetic mean.

    Mean = Sum of observed values
           / Number of observed values

Mean imputation is sensitive to outliers.

### Median Imputation

Replace missing values with the median.

The median is more robust to extreme
values than the arithmetic mean.

### Mode Imputation

Replace missing categorical values
with the most frequently occurring value.

This experiment uses:

- Age: Median
- Marks: Median
- Attendance: Median
- Gender: Mode
- Department: Mode

## Duplicate Removal

Duplicate records can introduce bias
and distort statistical calculations.

Pandas provides:

    dataframe.duplicated()

    dataframe.drop_duplicates()

This experiment removes exact duplicate
rows before calculating imputation values.

## Outlier Detection

An outlier is an observation that differs
substantially from the remaining data.

This experiment uses the Interquartile
Range method.

### Interquartile Range

    IQR = Q3 - Q1

Where:

- Q1 = First quartile
- Q3 = Third quartile

Lower bound:

    Q1 - 1.5 * IQR

Upper bound:

    Q3 + 1.5 * IQR

Observations outside these bounds
are identified as potential outliers.

### Outlier Treatment

The experiment demonstrates clipping
potential outliers to the calculated
IQR boundaries.

Clipping is an educational demonstration.
Real-world outliers must be investigated
before modifying or removing them.

## Min-Max Normalization

Transforms numerical values to a
specified range, commonly zero to one.

    X_normalized = (X - X_min)
                   / (X_max - X_min)

Example:

    X = 70
    Minimum = 50
    Maximum = 90

    Normalized value = (70 - 50)
                       / (90 - 50)

                     = 0.5

## Standardization

Transforms numerical features using
their mean and standard deviation.

    Z = (X - Mean) / Standard Deviation

For a nonconstant feature, the transformed
training data has approximately zero mean
and unit population variance.

## Categorical Encoding

Machine learning algorithms often
require numerical representations.

### Label Encoding

Assigns an integer to each category.

Example:

    Female -> 0
    Male   -> 1

Integer encoding can introduce artificial
ordering for nominal categories.

### One-Hot Encoding

Creates a separate binary column
for each category.

Example:

| Department | AIML | CSE | IT |
|------------|------|-----|----|
| AIML | 1 | 0 | 0 |
| CSE | 0 | 1 | 0 |
| IT | 0 | 0 | 1 |

One-hot encoding is used for Gender
and Department in the final dataset.

## Dataset Description

A synthetic student dataset is used
for demonstrating preprocessing.

| Attribute | Description |
|-----------|-------------|
| Student_ID | Unique student identifier |
| Name | Student name |
| Age | Student age |
| Gender | Gender category |
| Department | Academic department |
| Marks | Examination marks |
| Attendance | Attendance percentage |

The dataset intentionally includes:

- Missing numerical values
- Missing categorical values
- Duplicate records
- An unusually high age value
- Inconsistent text formatting

The data is synthetic and does not
represent actual student records.

## Preprocessing Workflow

    Raw Dataset
         |
         v
    Inspect Data
         |
         v
    Remove Duplicates
         |
         v
    Standardize Text
         |
         v
    Handle Missing Values
         |
         v
    Detect and Treat Outliers
         |
         v
    Normalize / Standardize
         |
         v
    Encode Categorical Features
         |
         v
    Discretize Marks
         |
         v
    Export Processed Dataset

## Algorithm

1. Start.
2. Import required libraries.
3. Load the student CSV dataset.
4. Display dataset dimensions.
5. Calculate missing value counts.
6. Identify and remove duplicate records.
7. Correct inconsistent text formatting.
8. Replace missing numerical values
   using median imputation.
9. Replace missing categorical values
   using mode imputation.
10. Calculate IQR boundaries.
11. Identify and clip potential age outliers.
12. Perform Min-Max normalization.
13. Perform Z-score standardization.
14. Demonstrate label encoding.
15. Perform one-hot encoding.
16. Discretize examination marks.
17. Save the processed datasets.
18. Generate visualizations.
19. Verify the processed data.
20. Stop.

## Pseudocode

    PREPROCESS(Data):

        Inspect(Data)

        Data = RemoveDuplicates(Data)

        Data = StandardizeText(Data)

        for NumericalColumn in Data:

            ReplaceMissingWithMedian(
                NumericalColumn
            )

        for CategoricalColumn in Data:

            ReplaceMissingWithMode(
                CategoricalColumn
            )

        Q1 = FirstQuartile(Age)

        Q3 = ThirdQuartile(Age)

        IQR = Q3 - Q1

        Lower = Q1 - 1.5 * IQR

        Upper = Q3 + 1.5 * IQR

        Age = Clip(Age, Lower, Upper)

        Normalized = MinMaxScale(Data)

        Standardized = StandardScale(Data)

        Encoded = OneHotEncode(Data)

        SaveProcessedData()

## Complexity Analysis

Let:

- N = Number of observations
- D = Number of input features
- K = Total number of encoded categories

| Operation | Approximate Complexity |
|-----------|------------------------|
| Missing value inspection | O(N * D) |
| Duplicate detection | O(N * D) expected |
| Mean calculation | O(N) per feature |
| Median and quartile calculation | O(N log N) conservative bound |
| Min-Max normalization | O(N * D) |
| Standardization | O(N * D) |
| Dense one-hot encoding | O(N * K) |

Actual complexity depends on the
library implementation and data types.

## Data Leakage Consideration

This experiment demonstrates preprocessing
on a complete synthetic dataset.

For predictive machine learning:

- Split data into training and testing sets.
- Fit imputers and scalers only on training data.
- Transform test data using training parameters.
- Prefer Scikit-learn pipelines.

Fitting preprocessing parameters on the
test dataset can cause data leakage.

## Applications

- Machine learning pipelines
- Business intelligence
- Customer analytics
- Healthcare analytics
- Data warehouse ETL
- Financial data analysis
- Educational data mining
- Predictive analytics

## Advantages

- Improves data consistency.
- Handles incomplete observations.
- Reduces duplicate information.
- Provides numerical feature representations.
- Supports reliable statistical analysis.

## Limitations

- Imputation can introduce bias.
- Outlier clipping can remove useful information.
- Encoding can increase dimensionality.
- Preprocessing decisions depend on the domain.
- Incorrect preprocessing can cause data leakage.

## Result

Various data preprocessing techniques
are implemented using Python.

The experiment demonstrates missing value
handling, duplicate removal, outlier
treatment, normalization, standardization,
categorical encoding and discretization.

The processed datasets and visualizations
are exported for further analysis.
