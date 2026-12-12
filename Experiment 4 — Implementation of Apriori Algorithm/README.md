# Experiment 4: Implementation of Apriori Algorithm

## Aim

To implement the Apriori algorithm for
discovering frequent itemsets and generating
association rules from transactional datasets.

## Objectives

- Understand the Apriori algorithm.
- Understand the downward-closure property.
- Generate candidate itemsets.
- Implement candidate pruning.
- Calculate support counts.
- Discover frequent itemsets.
- Generate association rules.
- Calculate confidence and lift.
- Understand the effect of minimum support.
- Analyze algorithm complexity.

## Software Requirements

- Python 3.x
- Pandas
- Matplotlib
- Visual Studio Code

## Theory

Apriori is a frequent itemset mining
algorithm introduced by Rakesh Agrawal
and Ramakrishnan Srikant in 1994.

It discovers frequently occurring
combinations of items in transactional
databases.

The algorithm uses a level-wise search
approach, beginning with individual items
and progressively generating larger
frequent itemsets.

## Basic Terminology

### Transaction

A collection of items associated with
a particular event.

Example:

    T1 = {Bread, Milk, Butter}

### Itemset

A collection of one or more items.

### K-Itemset

An itemset containing exactly K items.

Examples:

    1-itemset: {Bread}

    2-itemset: {Bread, Milk}

    3-itemset: {Bread, Milk, Butter}

### Support Count

The number of transactions containing
a particular itemset.

### Support

The proportion of transactions containing
a particular itemset.

    Support(X) = Count(X) / N

Where N is the total number of transactions.

### Frequent Itemset

An itemset satisfying the specified
minimum support threshold.

## Apriori Principle

Every nonempty subset of a frequent
itemset must also be frequent.

Similarly, if an itemset is infrequent,
none of its supersets can be frequent.

This property is called the
downward-closure or anti-monotonicity
property of support.

## Example

Suppose:

    {Bread, Milk}

is infrequent.

Then:

    {Bread, Milk, Butter}

cannot be frequent.

Therefore, the larger itemset can be
pruned without counting its support.

## Working of Apriori

### Step 1: Generate Candidate 1-Itemsets

Identify all distinct items in the
transaction database.

The candidate set is represented as C1.

### Step 2: Generate Frequent 1-Itemsets

Calculate the support of every candidate.

Retain candidates satisfying minimum support.

The resulting frequent itemsets are
represented as L1.

### Step 3: Candidate Generation

Generate candidate K-itemsets by joining
compatible frequent (K-1)-itemsets.

This operation is called the join step.

### Step 4: Candidate Pruning

Remove any candidate whose (K-1)-itemset
subset is not frequent.

This operation is called the prune step.

### Step 5: Support Counting

Scan the transaction database and count
the occurrences of remaining candidates.

### Step 6: Frequent Itemset Selection

Retain candidates satisfying the
minimum support threshold.

### Step 7: Repeat

Repeat candidate generation, pruning
and support counting until no additional
frequent itemsets can be generated.

### Step 8: Association Rule Generation

Generate association rules from frequent
itemsets containing at least two items.

Retain rules satisfying minimum confidence.

## Join Step

Suppose the frequent 2-itemsets are:

    {A, B}
    {A, C}
    {B, C}

Joining compatible itemsets produces:

    {A, B, C}

## Prune Step

Before evaluating {A, B, C}, verify that
all its 2-itemset subsets are frequent:

    {A, B}
    {A, C}
    {B, C}

If any subset is infrequent, the
candidate is eliminated.

## Association Rule Generation

For a frequent itemset L, generate
nonempty proper subsets X.

For each subset:

    Y = L - X

Construct the rule:

    X -> Y

Calculate support, confidence and lift.

## Confidence

    Confidence(X -> Y) =
        Support(X union Y) / Support(X)

## Lift

    Lift(X -> Y) =
        Confidence(X -> Y) / Support(Y)

Interpretation:

- Lift > 1: Positive association.
- Lift = 1: Independence in observed data.
- Lift < 1: Negative association.

## Maximal Frequent Itemset

A frequent itemset having no frequent
proper superset.

## Closed Frequent Itemset

A frequent itemset having no proper
superset with the same support count.

Every maximal frequent itemset is closed,
but every closed frequent itemset is not
necessarily maximal.

## Experiment Configuration

| Parameter | Value |
|-----------|-------|
| Dataset | Synthetic retail transactions |
| Transactions | 9 |
| Unique items | 5 |
| Minimum support count | 2 |
| Minimum support | 2/9 |
| Minimum confidence | 0.60 |
| Implementation | From scratch |

## Transaction Dataset

| Transaction | Items |
|-------------|-------|
| T1 | I1, I2, I5 |
| T2 | I2, I4 |
| T3 | I2, I3 |
| T4 | I1, I2, I4 |
| T5 | I1, I3 |
| T6 | I2, I3 |
| T7 | I1, I3 |
| T8 | I1, I2, I3, I5 |
| T9 | I1, I2, I3 |

## Algorithm

1. Start.
2. Define the transaction database.
3. Specify minimum support count.
4. Identify distinct items.
5. Generate candidate 1-itemsets.
6. Calculate candidate support counts.
7. Generate frequent 1-itemsets.
8. Set K = 2.
9. Join frequent (K-1)-itemsets.
10. Generate candidate K-itemsets.
11. Prune candidates with infrequent subsets.
12. Count candidate occurrences.
13. Retain candidates satisfying minimum support.
14. Store frequent K-itemsets.
15. Increment K.
16. Repeat until no further frequent itemsets exist.
17. Generate association rules.
18. Calculate confidence and lift.
19. Filter rules using minimum confidence.
20. Identify maximal and closed frequent itemsets.
21. Export results.
22. Generate visualizations.
23. Stop.

## Pseudocode

    APRIORI(Transactions, MinSupportCount):

        C1 = GenerateSingleItems(Transactions)

        L1 = FilterBySupport(C1)

        AllFrequent = L1

        K = 2

        Previous = L1

        while Previous is not empty:

            Candidates = Join(Previous)

            Candidates = Prune(Candidates, Previous)

            Current = FilterBySupport(Candidates)

            AllFrequent = AllFrequent union Current

            Previous = Current

            K = K + 1

        return AllFrequent

## Association Rule Pseudocode

    GENERATE_RULES(FrequentItemsets):

        Rules = empty list

        for each frequent itemset L:

            if Size(L) >= 2:

                for each nonempty proper subset X:

                    Y = L - X

                    Confidence =
                        Support(L) / Support(X)

                    if Confidence >= MinConfidence:

                        Lift =
                            Confidence / Support(Y)

                        Add rule X -> Y

        return Rules

## Complexity Analysis

Let:

- N = Number of transactions
- M = Number of distinct items
- Ck = Number of candidates at level K
- Fk = Number of frequent itemsets at level K

### Candidate Generation

Pairwise joining of previous frequent
itemsets requires approximately:

    O(F(k-1)^2 * K)

### Support Counting

For hash-set transactions, testing
whether a K-itemset is contained in
a transaction requires O(K) expected time.

Support counting at level K requires:

    O(N * Ck * K)

### Candidate Pruning

Checking K subsets of size K-1
requires approximately O(K^2)
per candidate.

### Worst-Case Complexity

The number of possible nonempty itemsets is:

    2^M - 1

Therefore, Apriori has exponential
worst-case time and space requirements.

The number of possible directed
association rules over M items is:

    3^M - 2^(M+1) + 1

This explains why low support thresholds
can generate extremely large outputs.

## Applications

- Market basket analysis
- Retail recommendation systems
- Customer purchase analysis
- Web usage mining
- Medical pattern discovery
- Cross-selling
- Inventory planning
- Business intelligence

## Advantages

- Simple and interpretable algorithm.
- Uses systematic candidate generation.
- Eliminates impossible candidates.
- Discovers meaningful frequent patterns.
- Provides understandable association rules.

## Limitations

- Requires repeated transaction scans.
- Candidate generation can be expensive.
- Performs poorly on dense datasets
  containing many frequent combinations.
- Sensitive to minimum support selection.
- Association does not establish causation.

## Apriori vs FP-Growth

| Feature | Apriori | FP-Growth |
|---------|---------|-----------|
| Candidate generation | Explicit | Avoids Apriori-style candidates |
| Main structure | Candidate itemsets | FP-tree |
| Database scans | Multiple levels | Typically two initial scans |
| Implementation | Relatively simple | More complex |
| Large dense datasets | Can be expensive | Often more efficient |

## Result

The Apriori algorithm is implemented
from scratch using Python.

Candidate generation, subset pruning,
support counting, frequent itemset
generation and association rule
generation are demonstrated.

Maximal and closed frequent itemsets
are also identified.

## References

1. Jiawei Han, Micheline Kamber and Jian Pei,
   Data Mining: Concepts and Techniques.

2. Rakesh Agrawal and Ramakrishnan Srikant,
   Fast Algorithms for Mining Association Rules,
   VLDB, 1994.
