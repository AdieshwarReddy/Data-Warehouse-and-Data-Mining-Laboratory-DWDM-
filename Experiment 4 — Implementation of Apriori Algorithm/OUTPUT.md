# Experiment 4: Apriori Algorithm - Output

## Experiment Configuration

| Parameter | Value |
|-----------|-------|
| Programming language | Python |
| Implementation | From scratch |
| Transactions | 9 |
| Unique items | 5 |
| Minimum support count | 2 |
| Minimum support | 0.2222 |
| Minimum confidence | 0.60 |

## Transaction Database

    T1: {I1, I2, I5}
    T2: {I2, I4}
    T3: {I2, I3}
    T4: {I1, I2, I4}
    T5: {I1, I3}
    T6: {I2, I3}
    T7: {I1, I3}
    T8: {I1, I2, I3, I5}
    T9: {I1, I2, I3}

## Level 1: Candidate Itemsets

| Candidate | Support Count | Status |
|-----------|---------------|--------|
| I1 | 6 | Frequent |
| I2 | 7 | Frequent |
| I3 | 6 | Frequent |
| I4 | 2 | Frequent |
| I5 | 2 | Frequent |

Frequent 1-itemsets:

    L1 = 5

## Level 2: Candidate Itemsets

| Candidate | Support Count | Status |
|-----------|---------------|--------|
| I1, I2 | 4 | Frequent |
| I1, I3 | 4 | Frequent |
| I1, I4 | 1 | Infrequent |
| I1, I5 | 2 | Frequent |
| I2, I3 | 4 | Frequent |
| I2, I4 | 2 | Frequent |
| I2, I5 | 2 | Frequent |
| I3, I4 | 0 | Infrequent |
| I3, I5 | 1 | Infrequent |
| I4, I5 | 0 | Infrequent |

Frequent 2-itemsets:

    L2 = 6

## Level 3: Candidate Generation

Generated candidates:

    {I1, I2, I3}
    {I1, I2, I5}
    {I1, I3, I5}
    {I2, I3, I4}
    {I2, I3, I5}
    {I2, I4, I5}

Candidates removed through subset pruning:

    {I1, I3, I5}
    {I2, I3, I4}
    {I2, I3, I5}
    {I2, I4, I5}

Remaining candidates:

| Candidate | Support Count | Status |
|-----------|---------------|--------|
| I1, I2, I3 | 2 | Frequent |
| I1, I2, I5 | 2 | Frequent |

Frequent 3-itemsets:

    L3 = 2

## Level 4: Candidate Generation

Generated candidate:

    {I1, I2, I3, I5}

This candidate is pruned because
not all of its 3-itemset subsets
are frequent.

Frequent 4-itemsets:

    L4 = 0

The algorithm terminates.

## Frequent Itemset Summary

| Level | Frequent Itemsets |
|-------|-------------------|
| L1 | 5 |
| L2 | 6 |
| L3 | 2 |
| L4 | 0 |
| Total | 13 |

## Candidate Statistics

| Level | Generated | Pruned | Evaluated | Frequent |
|-------|-----------|--------|-----------|----------|
| 1 | 5 | 0 | 5 | 5 |
| 2 | 10 | 0 | 10 | 6 |
| 3 | 6 | 4 | 2 | 2 |
| 4 | 1 | 1 | 0 | 0 |
| Total | 22 | 5 | 17 | 13 |

## All Frequent Itemsets

| Itemset | Support Count | Support |
|---------|---------------|---------|
| I1 | 6 | 0.6667 |
| I2 | 7 | 0.7778 |
| I3 | 6 | 0.6667 |
| I4 | 2 | 0.2222 |
| I5 | 2 | 0.2222 |
| I1, I2 | 4 | 0.4444 |
| I1, I3 | 4 | 0.4444 |
| I1, I5 | 2 | 0.2222 |
| I2, I3 | 4 | 0.4444 |
| I2, I4 | 2 | 0.2222 |
| I2, I5 | 2 | 0.2222 |
| I1, I2, I3 | 2 | 0.2222 |
| I1, I2, I5 | 2 | 0.2222 |

## Association Rules

Minimum confidence:

    0.60

| Antecedent | Consequent | Support | Confidence | Lift |
|------------|------------|---------|------------|------|
| I5 | I1, I2 | 0.2222 | 1.0000 | 2.2500 |
| I2, I5 | I1 | 0.2222 | 1.0000 | 1.5000 |
| I5 | I1 | 0.2222 | 1.0000 | 1.5000 |
| I1, I5 | I2 | 0.2222 | 1.0000 | 1.2857 |
| I4 | I2 | 0.2222 | 1.0000 | 1.2857 |
| I5 | I2 | 0.2222 | 1.0000 | 1.2857 |
| I1 | I3 | 0.4444 | 0.6667 | 1.0000 |
| I3 | I1 | 0.4444 | 0.6667 | 1.0000 |
| I1 | I2 | 0.4444 | 0.6667 | 0.8571 |
| I3 | I2 | 0.4444 | 0.6667 | 0.8571 |

Total association rules:

    10

## Manual Calculation

Consider:

    I5 -> {I1, I2}

Support:

    2 / 9 = 0.2222

Confidence:

    2 / 2 = 1.0000

Lift:

    1 / (4 / 9) = 2.2500

## Maximal Frequent Itemsets

| Itemset | Support Count |
|---------|---------------|
| I2, I4 | 2 |
| I1, I2, I3 | 2 |
| I1, I2, I5 | 2 |

Total maximal frequent itemsets:

    3

## Closed Frequent Itemsets

| Itemset | Support Count |
|---------|---------------|
| I1 | 6 |
| I2 | 7 |
| I3 | 6 |
| I1, I2 | 4 |
| I1, I3 | 4 |
| I2, I3 | 4 |
| I2, I4 | 2 |
| I1, I2, I3 | 2 |
| I1, I2, I5 | 2 |

Total closed frequent itemsets:

    9

## Generated Output Files

    outputs/
    ├── transactions.csv
    ├── frequent_itemsets.csv
    ├── association_rules.csv
    ├── positive_association_rules.csv
    ├── maximal_itemsets.csv
    ├── closed_itemsets.csv
    ├── candidate_statistics.csv
    ├── candidate_history.csv
    ├── support_comparison.csv
    ├── experiment_summary.csv
    ├── candidate_statistics.png
    ├── frequent_itemsets.png
    ├── association_rule_lift.png
    └── support_comparison.png

## Visualizations

### Candidate Generation

![Candidate Statistics](outputs/candidate_statistics.png)

### Frequent Itemsets

![Frequent Itemsets](outputs/frequent_itemsets.png)

### Association Rule Lift

![Association Rules](outputs/association_rule_lift.png)

### Minimum Support Comparison

![Support Comparison](outputs/support_comparison.png)

Images become available after executing
the program and uploading generated files.

## Test Cases

### Test Case 1: Single Item Support

Input:

    {I2}

Expected output:

    Support Count = 7

### Test Case 2: Frequent Pair

Input:

    {I1, I2}

Expected output:

    Support Count = 4
    Status = Frequent

### Test Case 3: Infrequent Pair

Input:

    {I1, I4}

Expected output:

    Support Count = 1
    Status = Infrequent

### Test Case 4: Candidate Pruning

Input:

    {I1, I3, I5}

Expected output:

    Candidate pruned because
    {I3, I5} is infrequent.

### Test Case 5: Frequent Triple

Input:

    {I1, I2, I5}

Expected output:

    Support Count = 2
    Status = Frequent

### Test Case 6: Association Rule

Input:

    I5 -> {I1, I2}

Expected output:

    Confidence = 1.0000
    Lift = 2.2500

### Test Case 7: Invalid Support Threshold

Input:

    Minimum Support Count = 0

Expected output:

    ValueError: Invalid minimum support count.

### Test Case 8: Empty Transaction Database

Input:

    []

Expected output:

    ValueError: Transaction database cannot be empty.

### Test Case 9: Exhaustive Verification

Compare Apriori results against exhaustive
enumeration of all possible itemsets.

Expected output:

    Both methods produce identical
    frequent itemsets and support counts.

## Experiment Summary

| Metric | Expected Value |
|--------|----------------|
| Transactions | 9 |
| Unique items | 5 |
| Frequent itemsets | 13 |
| Association rules | 10 |
| Maximal frequent itemsets | 3 |
| Closed frequent itemsets | 9 |
| Highest lift | 2.25 |

## Observations

1. Apriori discovers frequent itemsets
   using a level-wise approach.

2. Candidate pruning eliminates itemsets
   that cannot be frequent.

3. Support counting determines whether
   candidates satisfy minimum support.

4. Higher minimum support reduces or
   preserves the number of frequent itemsets.

5. Association rules are generated from
   frequent itemsets of size two or more.

6. Maximal frequent itemsets provide
   a compact representation of patterns.

7. Closed frequent itemsets preserve
   more support information.

8. Apriori can have exponential
   worst-case complexity.

## Result

The Apriori algorithm is implemented
from scratch using Python.

Candidate generation, subset pruning,
support counting and association rule
generation are demonstrated.

Maximal and closed frequent itemsets
are identified successfully in the
expected results.

## Verification Status

The displayed outputs are expected
results for the supplied dataset.

Actual execution, generated reports
and built-in assertions must be
verified before academic submission.
