# Experiment 3: Association Rule Mining - Output

## Experiment Configuration

| Parameter | Value |
|-----------|-------|
| Programming language | Python |
| Library | MLxtend |
| Dataset | Synthetic retail transactions |
| Transactions | 10 |
| Unique products | 5 |
| Minimum support | 0.30 |
| Minimum confidence | 0.60 |
| Positive association | Lift > 1 |

## Transaction Dataset

| Transaction | Items |
|-------------|-------|
| T1 | Bread, Milk, Butter |
| T2 | Bread, Butter |
| T3 | Milk, Eggs |
| T4 | Bread, Milk, Butter |
| T5 | Bread, Eggs |
| T6 | Milk, Butter |
| T7 | Bread, Milk, Butter, Eggs |
| T8 | Bread, Butter |
| T9 | Milk, Eggs, Tea |
| T10 | Bread, Milk, Tea |

## Transaction Encoding

| Transaction | Bread | Butter | Eggs | Milk | Tea |
|-------------|-------|--------|------|------|-----|
| T1 | 1 | 1 | 0 | 1 | 0 |
| T2 | 1 | 1 | 0 | 0 | 0 |
| T3 | 0 | 0 | 1 | 1 | 0 |
| T4 | 1 | 1 | 0 | 1 | 0 |
| T5 | 1 | 0 | 1 | 0 | 0 |
| T6 | 0 | 1 | 0 | 1 | 0 |
| T7 | 1 | 1 | 1 | 1 | 0 |
| T8 | 1 | 1 | 0 | 0 | 0 |
| T9 | 0 | 0 | 1 | 1 | 1 |
| T10 | 1 | 0 | 0 | 1 | 1 |

Encoded dataset shape:

    (10, 5)

## Individual Item Frequency

| Item | Count | Support |
|------|-------|---------|
| Bread | 7 | 0.70 |
| Milk | 7 | 0.70 |
| Butter | 6 | 0.60 |
| Eggs | 4 | 0.40 |
| Tea | 2 | 0.20 |

## Frequent Itemsets

Minimum support:

    0.30

### Frequent 1-Itemsets

| Itemset | Count | Support |
|---------|-------|---------|
| Bread | 7 | 0.70 |
| Milk | 7 | 0.70 |
| Butter | 6 | 0.60 |
| Eggs | 4 | 0.40 |

### Frequent 2-Itemsets

| Itemset | Count | Support |
|---------|-------|---------|
| Bread, Butter | 5 | 0.50 |
| Bread, Milk | 4 | 0.40 |
| Butter, Milk | 4 | 0.40 |
| Eggs, Milk | 3 | 0.30 |

### Frequent 3-Itemsets

| Itemset | Count | Support |
|---------|-------|---------|
| Bread, Butter, Milk | 3 | 0.30 |

### Frequent Itemset Summary

| Itemset Size | Count |
|--------------|-------|
| 1 | 4 |
| 2 | 4 |
| 3 | 1 |
| Total | 9 |

## Generated Association Rules

Minimum confidence:

    0.60

| Antecedent | Consequent | Support | Confidence | Lift |
|------------|------------|---------|------------|------|
| Bread, Milk | Butter | 0.30 | 0.7500 | 1.2500 |
| Butter | Bread | 0.50 | 0.8333 | 1.1905 |
| Bread | Butter | 0.50 | 0.7143 | 1.1905 |
| Butter, Milk | Bread | 0.30 | 0.7500 | 1.0714 |
| Eggs | Milk | 0.30 | 0.7500 | 1.0714 |
| Butter | Milk | 0.40 | 0.6667 | 0.9524 |
| Bread, Butter | Milk | 0.30 | 0.6000 | 0.8571 |

## Positive Association Rules

Rules with lift greater than one:

| Rule | Lift |
|------|------|
| Bread, Milk -> Butter | 1.2500 |
| Butter -> Bread | 1.1905 |
| Bread -> Butter | 1.1905 |
| Butter, Milk -> Bread | 1.0714 |
| Eggs -> Milk | 1.0714 |

Total positive rules:

    5

## Manual Calculation

Consider the rule:

    Bread -> Butter

Total transactions:

    N = 10

Transactions containing Bread:

    Count(Bread) = 7

Transactions containing Butter:

    Count(Butter) = 6

Transactions containing both:

    Count(Bread, Butter) = 5

### Support

    Support = 5 / 10

            = 0.50

### Confidence

    Confidence = 5 / 7

               = 0.7142857

               = 71.43%

### Lift

    Lift = 0.7142857 / 0.60

         = 1.1904762

### Leverage

    Leverage = 0.50 - (0.70 * 0.60)

             = 0.08

### Conviction

    Conviction = (1 - 0.60)
                 / (1 - 0.7142857)

               = 1.40

## Highest Lift Rule

    Bread, Milk -> Butter

    Support = 0.30

    Confidence = 0.75

    Lift = 1.25

Interpretation:

75 percent of transactions containing
both Bread and Milk also contain Butter.

The observed joint occurrence is
1.25 times the independence baseline.

This is a statistical relationship
within the supplied sample and does
not establish a causal relationship.

## Threshold Sensitivity Analysis

The program compares combinations of:

Minimum support:

    0.20, 0.30, 0.40, 0.50

Minimum confidence:

    0.50, 0.60, 0.80

A total of 12 threshold configurations
are evaluated.

The results are exported to:

    outputs/threshold_comparison.csv

Increasing minimum support generally
reduces or preserves the number of
frequent itemsets.

Increasing minimum confidence generally
reduces or preserves the number of
accepted association rules when the
frequent itemsets remain unchanged.

## Generated Output Files

    outputs/
    ├── transactions.csv
    ├── encoded_transactions.csv
    ├── item_frequency.csv
    ├── frequent_itemsets.csv
    ├── association_rules.csv
    ├── positive_association_rules.csv
    ├── manual_rule_calculation.csv
    ├── item_cooccurrence.csv
    ├── threshold_comparison.csv
    ├── experiment_summary.csv
    ├── item_frequency.png
    ├── frequent_itemsets.png
    ├── support_confidence_lift.png
    ├── top_association_rules.png
    ├── item_cooccurrence.png
    └── threshold_comparison.png

## Visualizations

### Product Frequency

![Product Frequency](outputs/item_frequency.png)

### Frequent Itemsets

![Frequent Itemsets](outputs/frequent_itemsets.png)

### Support, Confidence and Lift

![Association Rules](outputs/support_confidence_lift.png)

### Rules Ranked by Lift

![Top Rules](outputs/top_association_rules.png)

### Product Co-occurrence Matrix

![Co-occurrence](outputs/item_cooccurrence.png)

### Threshold Sensitivity

![Threshold Comparison](outputs/threshold_comparison.png)

Images become available after executing
the program and uploading generated files.

## Test Cases

### Test Case 1: Transaction Count

Expected output:

    10 transactions

### Test Case 2: Transaction Encoding

Expected output:

    Shape: (10, 5)

### Test Case 3: Item Support

Input:

    Bread

Expected output:

    Support = 0.70

### Test Case 4: Infrequent Item

Input:

    Tea

Expected output:

    Support = 0.20

    Excluded at minimum support 0.30.

### Test Case 5: Frequent Pair

Input:

    Bread, Butter

Expected output:

    Support = 0.50

### Test Case 6: Confidence

Input:

    Bread -> Butter

Expected output:

    Confidence = 0.7142857

### Test Case 7: Lift

Input:

    Bread -> Butter

Expected output:

    Lift = 1.1904762

### Test Case 8: Negative Association

Input:

    Butter -> Milk

Expected output:

    Lift = 0.952381

The rule satisfies the confidence
threshold but has lift below one.

### Test Case 9: Rule Generation

Expected output:

    Frequent Itemsets: 9

    Association Rules: 7

    Positive Association Rules: 5

### Test Case 10: Built-In Verification

Expected output:

    All 13 built-in assertions passed.

## Experiment Summary

| Metric | Value |
|--------|-------|
| Transactions | 10 |
| Unique items | 5 |
| Frequent itemsets | 9 |
| Association rules | 7 |
| Positive association rules | 5 |
| Highest lift | 1.25 |

## Observations

1. Transaction encoding converts product
   baskets into Boolean representations.

2. Minimum support removes infrequent
   itemsets.

3. Confidence measures the conditional
   occurrence of the consequent.

4. Lift evaluates associations relative
   to an independence baseline.

5. High confidence does not necessarily
   indicate positive association.

6. The number of discovered rules depends
   on support and confidence thresholds.

7. Association rules are interpretable
   but do not establish causation.

8. Small synthetic datasets are useful
   for understanding the algorithm but
   are insufficient for real business
   recommendations.

## Result

Association rule mining is implemented
using Python and MLxtend.

Frequent itemsets and association rules
are generated from retail transactions.

The rules are evaluated using support,
confidence, lift, leverage and conviction.

## Verification Status

The expected itemsets, association rules
and their counts were independently
verified using Python enumeration.

The complete MLxtend program and generated
visualizations must still be executed
and verified before academic submission.
