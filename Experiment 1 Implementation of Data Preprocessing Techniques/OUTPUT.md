# Experiment 1: Data Preprocessing - Output

## Experiment Configuration

| Parameter | Value |
|-----------|-------|
| Language | Python |
| Dataset | Synthetic Student Dataset |
| Original records | 16 |
| Original columns | 7 |
| Numerical features | 3 |
| Categorical features | 2 |
| Identifier columns | 2 |
| Missing value method | Median and Mode |
| Outlier method | IQR |
| Normalization | Min-Max Scaling |
| Standardization | Z-score |
| Encoding | Label and One-Hot Encoding |

## Original Dataset

    Dataset Shape: (16, 7)

    Total Missing Values: 5

    Duplicate Records: 1

## Missing Values Before Preprocessing

| Column | Missing Values |
|--------|----------------|
| Student_ID | 0 |
| Name | 0 |
| Age | 1 |
| Gender | 1 |
| Department | 1 |
| Marks | 1 |
| Attendance | 1 |
| Total | 5 |

## Duplicate Removal

    Original Records: 16

    Records After Removal: 15

    Duplicates Removed: 1

## Text Standardization

Inconsistent category values are
converted into a consistent format.

| Original | Corrected |
|----------|-----------|
| male | Male |
| female | Female |
| cse | CSE |
| aiml | AIML |

## Missing Value Treatment

| Column | Method | Missing Values |
|--------|--------|----------------|
| Age | Median | 1 |
| Marks | Median | 1 |
| Attendance | Median | 1 |
| Gender | Mode | 1 |
| Department | Mode | 1 |

Expected result:

    Remaining Missing Values: 0

Actual replacement values are recorded
in outputs/imputation_summary.csv.

## Outlier Detection

Method:

    IQR = Q3 - Q1

    Lower Bound = Q1 - 1.5 * IQR

    Upper Bound = Q3 + 1.5 * IQR

Expected potential outlier:

    Student ID: 111
    Name: Rohan
    Age: 75

The outlier is clipped to the calculated
upper boundary for demonstration.

Actual quartiles and treated values
are stored in the generated CSV files.

## Normalization Example

Given:

    X = 70
    Minimum = 50
    Maximum = 90

Calculation:

    Normalized = (70 - 50) / (90 - 50)

               = 0.5

Expected transformed range:

    0 to 1

## Standardization Example

Given:

    X = 80
    Mean = 70
    Standard Deviation = 10

Calculation:

    Z = (80 - 70) / 10

      = 1.0

Expected transformed feature means:

    Approximately zero

Expected population standard deviations
for nonconstant features:

    Approximately one

## Label Encoding

### Gender

| Category | Label |
|----------|-------|
| Female | 0 |
| Male | 1 |

### Department

| Category | Label |
|----------|-------|
| AIML | 0 |
| CSE | 1 |
| IT | 2 |

## One-Hot Encoding

| Gender | Gender_Female | Gender_Male |
|--------|---------------|-------------|
| Female | 1 | 0 |
| Male | 0 | 1 |

| Department | Department_AIML | Department_CSE | Department_IT |
|------------|-----------------|----------------|---------------|
| AIML | 1 | 0 | 0 |
| CSE | 0 | 1 | 0 |
| IT | 0 | 0 | 1 |

## Discretization

| Marks Range | Performance |
|-------------|-------------|
| Below 60 | Low |
| 60 to below 80 | Medium |
| 80 and above | High |

Examples:

    Marks = 55 -> Low

    Marks = 72 -> Medium

    Marks = 90 -> High

## Final Dataset Structure

The final transformed dataset contains:

1. Student_ID
2. Name
3. Age
4. Marks
5. Attendance
6. Gender_Female
7. Gender_Male
8. Department_AIML
9. Department_CSE
10. Department_IT
11. Performance

Expected shape:

    (15, 11)

Student_ID and Name are retained for
record identification, not as predictive
machine learning features.

Performance is derived from Marks.

If Performance is used as a prediction
target, Marks must be excluded to prevent
direct target leakage.

## Preprocessing Summary

| Metric | Before | After |
|--------|--------|-------|
| Records | 16 | 15 |
| Missing Values | 5 | 0 |
| Duplicate Records | 1 | 0 |

## Visualizations

### Missing Values Comparison

![Missing Values](outputs/missing_values_comparison.png)

### Outlier Treatment

![Outlier Treatment](outputs/outlier_comparison.png)

### Age Scaling

![Age Scaling](outputs/age_scaling.png)

### Marks Scaling

![Marks Scaling](outputs/marks_scaling.png)

### Attendance Scaling

![Attendance Scaling](outputs/attendance_scaling.png)

### Correlation Heatmap

![Correlation Heatmap](outputs/correlation_heatmap.png)

Images become available after executing
the program and uploading the generated
output files.

## Test Cases

### Test Case 1: Missing Numerical Value

Input:

    Age = NaN

Expected result:

    Replaced with median Age.

### Test Case 2: Missing Categorical Value

Input:

    Gender = NaN

Expected result:

    Replaced with the selected mode.

### Test Case 3: Duplicate Record

Input:

    Two identical student records.

Expected result:

    One duplicate record removed.

### Test Case 4: Inconsistent Formatting

Input:

    Department = cse

Expected output:

    Department = CSE

### Test Case 5: Outlier Detection

Input:

    Age = 75

Expected result:

    Identified as a potential outlier
    and clipped to the upper IQR bound.

### Test Case 6: Normalization

Expected result:

    All normalized numerical values
    lie between zero and one,
    within numerical tolerance.

### Test Case 7: Standardization

Expected result:

    Transformed numerical feature
    means are approximately zero.

### Test Case 8: Discretization

Input:

    Marks = 80

Expected output:

    Performance = High

### Test Case 9: Dataset Verification

Expected result:

    No missing values.
    No duplicate records.
    No infinite numerical values.

### Test Case 10: Built-In Assertions

Expected output:

    All 8 built-in assertions passed.

## Observations

1. Raw datasets can contain missing,
   inconsistent and duplicate information.

2. Duplicate removal prevents repeated
   observations from influencing statistics.

3. Median imputation handles missing
   numerical values.

4. Mode imputation handles missing
   categorical values.

5. IQR identifies potential outliers.

6. Min-Max scaling transforms values
   into a common numerical range.

7. Standardization centers features
   around their means.

8. One-hot encoding converts nominal
   categories into binary features.

9. Discretization converts continuous
   measurements into categories.

10. Preprocessing improves data quality
    but must be adapted to the intended
    analytical task.

## Result

Data preprocessing techniques are
implemented using Python.

The original synthetic student dataset
is cleaned, transformed and encoded.

The resulting datasets are exported
for further data mining applications.

## Verification Status

The results shown are expected results.

Actual execution, assertion results,
CSV files and generated visualizations
must be verified before submission.
