# Experiment 3: Association Rule Mining

## Aim

To implement association rule mining using
Python and discover meaningful relationships
between items in transactional datasets.

## Objectives

- Understand association rule mining.
- Perform market basket analysis.
- Encode transactional datasets.
- Generate frequent itemsets.
- Calculate support, confidence and lift.
- Generate and filter association rules.
- Visualize relationships between items.
- Export association rules for analysis.

## Software Requirements

- Python 3.x
- Pandas
- NumPy
- MLxtend
- Matplotlib
- Seaborn

## Theory

Association rule mining is an unsupervised
data mining technique used to discover
relationships and patterns among items
in large datasets.

It is commonly used in retail environments
to identify products that customers
frequently purchase together.

## Market Basket Analysis

Market basket analysis examines customer
transactions to identify combinations
of frequently purchased products.

Example:

Customers purchasing bread may also
frequently purchase butter.

This information can support product
recommendations, store layout decisions
and promotional strategies.

## Basic Terminology

### Item

An individual product or object.

Example: Milk

### Itemset

A collection of one or more items.

Example: Milk and Bread

### Transaction

A collection of items purchased together.

### Transaction Database

A collection of individual transactions.

### Frequent Itemset

An itemset whose support is greater than
or equal to a specified minimum support.

### Association Rule

An implication of the form:

    X -> Y

Where:

- X is the antecedent.
- Y is the consequent.
- X and Y are nonempty itemsets.
- X and Y do not contain common items.

Example:

    Bread -> Butter

This indicates a statistical relationship,
not necessarily a causal relationship.

## Association Rule Evaluation Metrics

### 1. Support

Support measures how frequently an
itemset occurs in the transaction database.

    Support(X) = Count(X) / N

For an association rule:

    Support(X -> Y) = Count(X union Y) / N

Where N is the total number of transactions.

### 2. Confidence

Confidence measures the proportion of
transactions containing X that also
contain Y.

    Confidence(X -> Y) =
        Support(X union Y) / Support(X)

Confidence is directional.

Confidence(X -> Y) may differ from
Confidence(Y -> X).

### 3. Lift

Lift compares the observed association
with the expected association under
statistical independence.

    Lift(X -> Y) =
        Confidence(X -> Y) / Support(Y)

Interpretation:

- Lift > 1: Positive association.
- Lift = 1: Independence in observed data.
- Lift < 1: Negative association.

A high lift does not prove causation
or guarantee future purchasing behavior.

### 4. Leverage

Leverage measures the difference between
observed and expected joint support.

    Leverage(X -> Y) =
        Support(X union Y)
        - Support(X) * Support(Y)

### 5. Conviction

Conviction compares the expected frequency
of rule violations with the observed
frequency of rule violations.

    Conviction(X -> Y) =
        (1 - Support(Y))
        / (1 - Confidence(X -> Y))

Conviction may be infinite for rules
with confidence equal to one, provided
the consequent is not universal.

## Example Calculation

Consider ten transactions.

- Bread appears in seven transactions.
- Butter appears in six transactions.
- Bread and Butter appear together
  in five transactions.

Support:

    Support(Bread, Butter) = 5 / 10
                          = 0.50

Confidence:

    Confidence(Bread -> Butter)
        = 0.50 / 0.70
        = 0.7143

Lift:

    Lift(Bread -> Butter)
        = 0.7143 / 0.60
        = 1.1905

Interpretation:

- Bread and Butter occur together in
  50 percent of transactions.
- Approximately 71.43 percent of
  Bread transactions contain Butter.
- The observed co-occurrence is about
  1.19 times the independence baseline.

## Transaction Encoding

Transactional datasets are converted
into Boolean representations.

Example:

| Transaction | Bread | Milk | Butter |
|-------------|-------|------|--------|
| T1 | True | True | False |
| T2 | True | False | True |
| T3 | False | True | True |

MLxtend provides TransactionEncoder
for this conversion.

## Frequent Itemset Generation

This experiment uses the Apriori
implementation provided by MLxtend.

Apriori uses the downward-closure property:

If an itemset is frequent, all its
nonempty subsets must also be frequent.

If an itemset is infrequent, none of
its supersets can be frequent.

A detailed from-scratch implementation
is covered in Experiment 4.

## Rule Generation

Association rules are generated from
frequent itemsets containing at least
two items.

For each frequent itemset L:

1. Generate nonempty proper subsets X.
2. Calculate Y = L - X.
3. Construct the rule X -> Y.
4. Calculate support and confidence.
5. Retain rules satisfying the threshold.
6. Calculate lift and other metrics.

## Experiment Configuration

| Parameter | Value |
|-----------|-------|
| Dataset | Synthetic retail transactions |
| Transactions | 10 |
| Unique products | 5 |
| Minimum support | 0.30 |
| Minimum confidence | 0.60 |
| Positive association threshold | Lift > 1 |

## Workflow

    Transaction Dataset
            |
            v
    Transaction Encoding
            |
            v
    Frequent Itemset Generation
            |
            v
    Association Rule Generation
            |
            v
    Support, Confidence and Lift
            |
            v
    Rule Filtering and Ranking
            |
            v
    Visualization and Export

## Algorithm

1. Start.
2. Import required Python libraries.
3. Define the transactional dataset.
4. Identify unique products.
5. Encode transactions using Boolean values.
6. Specify the minimum support threshold.
7. Generate frequent itemsets using Apriori.
8. Specify the minimum confidence threshold.
9. Generate association rules.
10. Calculate evaluation metrics.
11. Sort rules by lift and confidence.
12. Identify positively associated rules.
13. Export results to CSV files.
14. Generate visualizations.
15. Verify selected calculations.
16. Stop.

## Pseudocode

    ASSOCIATION_RULE_MINING(Transactions):

        Encoded = Encode(Transactions)

        FrequentItemsets = Apriori(
            Encoded,
            MinimumSupport
        )

        Rules = GenerateRules(
            FrequentItemsets,
            MinimumConfidence
        )

        for Rule in Rules:

            CalculateSupport(Rule)

            CalculateConfidence(Rule)

            CalculateLift(Rule)

        PositiveRules = Filter(
            Rules,
            Lift > 1
        )

        SortRules()

        ExportResults()

## Complexity Analysis

Let:

- N = Number of transactions
- M = Number of distinct items
- F = Number of frequent itemsets
- R = Number of generated rules

Transaction encoding requires O(N * M)
space for a dense Boolean representation.

The number of possible nonempty itemsets
is 2^M - 1.

Frequent itemset mining can therefore
have exponential worst-case complexity.

A frequent itemset of size K can produce
up to 2^K - 2 candidate association rules.

Sorting R rules requires O(R log R) time.

Apriori pruning reduces unnecessary
candidate evaluation but does not remove
the exponential worst-case behavior.

## Applications

- Market basket analysis
- Product recommendations
- Retail store layout
- Cross-selling strategies
- Promotional campaign analysis
- Web usage mining
- Customer behavior analysis
- Transaction pattern discovery

## Advantages

- Discovers interpretable relationships.
- Does not require labeled training data.
- Supports business decision-making.
- Identifies frequently co-occurring items.
- Provides quantitative rule metrics.

## Limitations

- Can generate a large number of rules.
- Results depend on threshold selection.
- Rare but important patterns may be missed.
- Frequent relationships may be coincidental.
- Association does not imply causation.
- Large item universes increase computation.

## Result

Association rule mining is implemented
using Python and MLxtend.

Frequent itemsets and association rules
are generated from synthetic retail
transactions.

Rules are evaluated using support,
confidence, lift, leverage and conviction.

Analytical results and visualizations
are exported for further interpretation.

## References

1. Jiawei Han, Micheline Kamber and Jian Pei,
   Data Mining: Concepts and Techniques.

2. MLxtend Frequent Patterns Documentation:
   https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/apriori/

3. MLxtend Association Rules Documentation:
   https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/association_rules/
