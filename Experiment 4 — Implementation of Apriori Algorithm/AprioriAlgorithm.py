"""
Experiment 4: Implementation of Apriori Algorithm

Features:
- Apriori implementation from scratch
- Candidate generation
- Subset pruning
- Support counting
- Frequent itemset generation
- Association rule generation
- Maximal and closed frequent itemsets
- Threshold comparison
- CSV reports and visualizations
"""

from itertools import combinations
from pathlib import Path
from fractions import Fraction

import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

MIN_SUPPORT_COUNT = 2
MIN_CONFIDENCE = Fraction(3, 5)


def heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def format_itemset(itemset):
    return "{" + ", ".join(sorted(itemset)) + "}"


def load_transactions():
    transactions = [
        {"I1", "I2", "I5"},
        {"I2", "I4"},
        {"I2", "I3"},
        {"I1", "I2", "I4"},
        {"I1", "I3"},
        {"I2", "I3"},
        {"I1", "I3"},
        {"I1", "I2", "I3", "I5"},
        {"I1", "I2", "I3"}
    ]

    return transactions


def display_transactions(transactions):
    heading("TRANSACTION DATABASE")

    records = []

    for index, transaction in enumerate(
        transactions, start=1
    ):
        print(
            f"T{index}: "
            f"{format_itemset(transaction)}"
        )

        records.append({
            "transaction": f"T{index}",
            "items": format_itemset(transaction)
        })

    print("\nTotal Transactions:", len(transactions))

    pd.DataFrame(records).to_csv(
        OUTPUT_DIR / "transactions.csv",
        index=False
    )


# Count occurrences of an itemset

def support_count(transactions, itemset):
    return sum(
        itemset.issubset(transaction)
        for transaction in transactions
    )


# Generate candidate 1-itemsets

def generate_single_candidates(transactions):
    items = sorted({
        item
        for transaction in transactions
        for item in transaction
    })

    return {
        frozenset([item])
        for item in items
    }


# Generate larger candidate itemsets

def generate_candidates(previous, k):
    previous = set(previous)

    ordered = sorted(
        tuple(sorted(itemset))
        for itemset in previous
    )

    joined = set()

    # Join compatible frequent itemsets

    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):

            first = ordered[i]
            second = ordered[j]

            if first[:k - 2] == second[:k - 2]:

                candidate = frozenset(
                    first + second
                )

                if len(candidate) == k:
                    joined.add(candidate)

    valid_candidates = set()
    pruned_candidates = set()

    # Apply Apriori subset pruning

    for candidate in joined:

        subsets = [
            frozenset(subset)
            for subset in combinations(
                sorted(candidate),
                k - 1
            )
        ]

        if all(
            subset in previous
            for subset in subsets
        ):
            valid_candidates.add(candidate)

        else:
            pruned_candidates.add(candidate)

    return (
        joined,
        valid_candidates,
        pruned_candidates
    )


# Apriori algorithm from scratch

def apriori(
    transactions,
    min_support_count,
    verbose=True
):
    if not transactions:
        raise ValueError(
            "Transaction database cannot be empty."
        )

    if not (
        1 <= min_support_count <= len(transactions)
    ):
        raise ValueError(
            "Invalid minimum support count."
        )

    candidates = generate_single_candidates(
        transactions
    )

    joined = candidates.copy()
    pruned = set()

    all_frequent = {}
    levels = {}
    statistics = []
    candidate_history = []

    k = 1

    while joined or candidates:

        if verbose:
            heading(f"LEVEL {k}")

            print(
                "Generated Candidates:",
                len(joined)
            )

            print(
                "Pruned Candidates:",
                len(pruned)
            )

        for itemset in sorted(
            pruned,
            key=lambda x: tuple(sorted(x))
        ):
            candidate_history.append({
                "level": k,
                "itemset": format_itemset(itemset),
                "support_count": None,
                "status": "Subset Pruned"
            })

            if verbose:
                print(
                    format_itemset(itemset),
                    "-> Subset Pruned"
                )

        frequent = {}

        # Evaluate remaining candidates

        for candidate in sorted(
            candidates,
            key=lambda x: tuple(sorted(x))
        ):
            count = support_count(
                transactions,
                candidate
            )

            is_frequent = (
                count >= min_support_count
            )

            status = (
                "Frequent"
                if is_frequent
                else "Infrequent"
            )

            candidate_history.append({
                "level": k,
                "itemset": format_itemset(candidate),
                "support_count": count,
                "status": status
            })

            if verbose:
                print(
                    f"{format_itemset(candidate):25}"
                    f"Count: {count:2} | {status}"
                )

            if is_frequent:
                frequent[candidate] = count

        levels[k] = frequent

        all_frequent.update(frequent)

        statistics.append({
            "level": k,
            "generated_candidates": len(joined),
            "subset_pruned": len(pruned),
            "evaluated_candidates": len(candidates),
            "frequent_itemsets": len(frequent)
        })

        if verbose:
            print(
                f"Frequent {k}-Itemsets:",
                len(frequent)
            )

        if not frequent:
            break

        k += 1

        joined, candidates, pruned = (
            generate_candidates(
                frequent.keys(),
                k
            )
        )

    return (
        all_frequent,
        levels,
        statistics,
        candidate_history
    )


# Generate association rules

def generate_rules(
    frequent_itemsets,
    transaction_count,
    min_confidence
):
    rules = []

    for itemset, count in frequent_itemsets.items():

        if len(itemset) < 2:
            continue

        ordered = sorted(itemset)

        for size in range(1, len(itemset)):

            for subset in combinations(
                ordered, size
            ):
                antecedent = frozenset(subset)

                consequent = (
                    itemset - antecedent
                )

                antecedent_count = (
                    frequent_itemsets[antecedent]
                )

                consequent_count = (
                    frequent_itemsets[consequent]
                )

                support = Fraction(
                    count,
                    transaction_count
                )

                confidence = Fraction(
                    count,
                    antecedent_count
                )

                if confidence < min_confidence:
                    continue

                consequent_support = Fraction(
                    consequent_count,
                    transaction_count
                )

                lift = (
                    confidence / consequent_support
                )

                rules.append({
                    "antecedent": format_itemset(
                        antecedent
                    ),
                    "consequent": format_itemset(
                        consequent
                    ),
                    "rule": (
                        format_itemset(antecedent)
                        + " -> "
                        + format_itemset(consequent)
                    ),
                    "support_count": count,
                    "support": float(support),
                    "confidence": float(confidence),
                    "lift": float(lift)
                })

    rules.sort(
        key=lambda rule: (
            -rule["lift"],
            -rule["confidence"],
            rule["rule"]
        )
    )

    return rules


# Find maximal frequent itemsets

def find_maximal_itemsets(frequent_itemsets):
    maximal = {}

    for itemset, count in frequent_itemsets.items():

        has_frequent_superset = any(
            itemset < other
            for other in frequent_itemsets
        )

        if not has_frequent_superset:
            maximal[itemset] = count

    return maximal


# Find closed frequent itemsets

def find_closed_itemsets(frequent_itemsets):
    closed = {}

    for itemset, count in frequent_itemsets.items():

        has_equal_support_superset = any(
            itemset < other
            and count == other_count
            for other, other_count
            in frequent_itemsets.items()
        )

        if not has_equal_support_superset:
            closed[itemset] = count

    return closed


def itemsets_to_dataframe(
    itemsets,
    transaction_count
):
    records = []

    ordered = sorted(
        itemsets.items(),
        key=lambda entry: (
            len(entry[0]),
            tuple(sorted(entry[0]))
        )
    )

    for itemset, count in ordered:
        records.append({
            "itemset": format_itemset(itemset),
            "length": len(itemset),
            "support_count": count,
            "support": count / transaction_count
        })

    return pd.DataFrame(
        records,
        columns=[
            "itemset",
            "length",
            "support_count",
            "support"
        ]
    )


def display_itemsets(
    title,
    itemsets,
    transaction_count,
    filename
):
    heading(title)

    dataframe = itemsets_to_dataframe(
        itemsets,
        transaction_count
    )

    print(
        dataframe.round(4).to_string(index=False)
    )

    print("\nTotal Itemsets:", len(itemsets))

    dataframe.to_csv(
        OUTPUT_DIR / filename,
        index=False
    )

    return dataframe


def display_rules(rules):
    heading("ASSOCIATION RULES")

    columns = [
        "antecedent",
        "consequent",
        "rule",
        "support_count",
        "support",
        "confidence",
        "lift"
    ]

    dataframe = pd.DataFrame(
        rules,
        columns=columns
    )

    print(
        dataframe[
            ["rule", "support", "confidence", "lift"]
        ].round(4).to_string(index=False)
    )

    print("\nTotal Association Rules:", len(rules))

    dataframe.to_csv(
        OUTPUT_DIR / "association_rules.csv",
        index=False
    )

    positive = dataframe[
        dataframe["lift"] > 1 + 1e-9
    ]

    positive.to_csv(
        OUTPUT_DIR / "positive_association_rules.csv",
        index=False
    )

    return dataframe


# Compare minimum support thresholds

def compare_support_thresholds(transactions):
    heading("MINIMUM SUPPORT COMPARISON")

    records = []

    for threshold in range(
        1,
        len(transactions) + 1
    ):
        frequent, _, stats, _ = apriori(
            transactions,
            threshold,
            verbose=False
        )

        rules = generate_rules(
            frequent,
            len(transactions),
            MIN_CONFIDENCE
        )

        records.append({
            "minimum_support_count": threshold,
            "minimum_support": (
                threshold / len(transactions)
            ),
            "frequent_itemsets": len(frequent),
            "association_rules": len(rules),
            "evaluated_candidates": sum(
                row["evaluated_candidates"]
                for row in stats
            )
        })

    comparison = pd.DataFrame(records)

    print(
        comparison.round(4).to_string(index=False)
    )

    comparison.to_csv(
        OUTPUT_DIR / "support_comparison.csv",
        index=False
    )

    return comparison


# Exhaustive verification for small datasets

def brute_force_frequent_itemsets(
    transactions,
    min_support_count
):
    items = sorted({
        item
        for transaction in transactions
        for item in transaction
    })

    frequent = {}

    for size in range(1, len(items) + 1):

        for combination in combinations(
            items, size
        ):
            itemset = frozenset(combination)

            count = support_count(
                transactions,
                itemset
            )

            if count >= min_support_count:
                frequent[itemset] = count

    return frequent


def verify_results(
    transactions,
    frequent,
    levels,
    rules,
    maximal,
    closed
):
    heading("RESULT VERIFICATION")

    expected = brute_force_frequent_itemsets(
        transactions,
        MIN_SUPPORT_COUNT
    )

    assert frequent == expected

    assert len(frequent) == 13

    assert len(levels[1]) == 5
    assert len(levels[2]) == 6
    assert len(levels[3]) == 2
    assert len(levels.get(4, {})) == 0

    assert len(rules) == 8

    assert len(maximal) == 3
    assert len(closed) == 9

    assert frequent[
        frozenset(["I1", "I2", "I5"])
    ] == 2

    assert all(
        rule["confidence"] >= float(
            MIN_CONFIDENCE
        ) - 1e-9
        for rule in rules
    )

    assert all(
        itemset in closed
        for itemset in maximal
    )

    print("All 12 built-in assertions passed.")

    print(
        "Apriori results match exhaustive enumeration."
    )


# Visualization: candidates per level

def plot_candidate_statistics(statistics):
    dataframe = pd.DataFrame(statistics)

    dataframe.set_index("level")[
        [
            "generated_candidates",
            "evaluated_candidates",
            "frequent_itemsets"
        ]
    ].plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.title("Apriori Candidate Generation")
    plt.xlabel("Itemset Size")
    plt.ylabel("Number of Itemsets")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "candidate_statistics.png",
        dpi=200
    )

    plt.close()


# Visualization: frequent itemset support

def plot_frequent_itemsets(dataframe):
    data = dataframe.sort_values(
        "support_count"
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        data["itemset"],
        data["support_count"]
    )

    plt.axvline(
        MIN_SUPPORT_COUNT,
        linestyle="--",
        label="Minimum Support Count"
    )

    plt.title("Frequent Itemset Support Counts")
    plt.xlabel("Support Count")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "frequent_itemsets.png",
        dpi=200
    )

    plt.close()


# Visualization: association rule lift

def plot_rules(dataframe):
    if dataframe.empty:
        return

    top = dataframe.head(10).sort_values(
        "lift"
    )

    plt.figure(figsize=(11, 6))

    plt.barh(
        top["rule"],
        top["lift"]
    )

    plt.axvline(
        1,
        linestyle="--",
        label="Independence Baseline"
    )

    plt.title("Association Rules Ranked by Lift")
    plt.xlabel("Lift")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "association_rule_lift.png",
        dpi=200
    )

    plt.close()


# Visualization: threshold comparison

def plot_support_comparison(comparison):
    plt.figure(figsize=(9, 6))

    plt.plot(
        comparison["minimum_support_count"],
        comparison["frequent_itemsets"],
        marker="o",
        label="Frequent Itemsets"
    )

    plt.plot(
        comparison["minimum_support_count"],
        comparison["association_rules"],
        marker="s",
        label="Association Rules"
    )

    plt.title("Effect of Minimum Support Count")
    plt.xlabel("Minimum Support Count")
    plt.ylabel("Count")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "support_comparison.png",
        dpi=200
    )

    plt.close()


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    heading("APRIORI ALGORITHM FROM SCRATCH")

    transactions = load_transactions()

    display_transactions(transactions)

    print(
        "Minimum Support Count:",
        MIN_SUPPORT_COUNT
    )

    print(
        "Minimum Support:",
        round(
            MIN_SUPPORT_COUNT / len(transactions),
            4
        )
    )

    print(
        "Minimum Confidence:",
        float(MIN_CONFIDENCE)
    )

    frequent, levels, stats, history = apriori(
        transactions,
        MIN_SUPPORT_COUNT
    )

    frequent_dataframe = display_itemsets(
        "ALL FREQUENT ITEMSETS",
        frequent,
        len(transactions),
        "frequent_itemsets.csv"
    )

    rules = generate_rules(
        frequent,
        len(transactions),
        MIN_CONFIDENCE
    )

    rules_dataframe = display_rules(rules)

    maximal = find_maximal_itemsets(frequent)

    closed = find_closed_itemsets(frequent)

    display_itemsets(
        "MAXIMAL FREQUENT ITEMSETS",
        maximal,
        len(transactions),
        "maximal_itemsets.csv"
    )

    display_itemsets(
        "CLOSED FREQUENT ITEMSETS",
        closed,
        len(transactions),
        "closed_itemsets.csv"
    )

    pd.DataFrame(stats).to_csv(
        OUTPUT_DIR / "candidate_statistics.csv",
        index=False
    )

    pd.DataFrame(history).to_csv(
        OUTPUT_DIR / "candidate_history.csv",
        index=False
    )

    comparison = compare_support_thresholds(
        transactions
    )

    verify_results(
        transactions,
        frequent,
        levels,
        rules,
        maximal,
        closed
    )

    plot_candidate_statistics(stats)

    plot_frequent_itemsets(
        frequent_dataframe
    )

    plot_rules(rules_dataframe)

    plot_support_comparison(comparison)

    summary = {
        "transactions": len(transactions),
        "minimum_support_count": MIN_SUPPORT_COUNT,
        "minimum_confidence": float(MIN_CONFIDENCE),
        "frequent_itemsets": len(frequent),
        "association_rules": len(rules),
        "maximal_itemsets": len(maximal),
        "closed_itemsets": len(closed)
    }

    pd.DataFrame([summary]).to_csv(
        OUTPUT_DIR / "experiment_summary.csv",
        index=False
    )

    heading("EXPERIMENT SUMMARY")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nApriori algorithm completed.")
    print("Output Directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
