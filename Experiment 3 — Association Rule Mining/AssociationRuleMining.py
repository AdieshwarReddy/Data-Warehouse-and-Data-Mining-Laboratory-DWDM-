"""
Experiment 3: Association Rule Mining

Market basket analysis using:
- Transaction encoding
- Frequent itemsets
- Support
- Confidence
- Lift
- Leverage
- Conviction
- Rule filtering and visualization
"""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import (
    apriori,
    association_rules
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

MIN_SUPPORT = 0.30
MIN_CONFIDENCE = 0.60


def heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def load_transactions():
    transactions = [
        ["Bread", "Milk", "Butter"],
        ["Bread", "Butter"],
        ["Milk", "Eggs"],
        ["Bread", "Milk", "Butter"],
        ["Bread", "Eggs"],
        ["Milk", "Butter"],
        ["Bread", "Milk", "Butter", "Eggs"],
        ["Bread", "Butter"],
        ["Milk", "Eggs", "Tea"],
        ["Bread", "Milk", "Tea"]
    ]

    heading("TRANSACTION DATASET")

    for index, transaction in enumerate(
        transactions, start=1
    ):
        print(f"T{index}: {', '.join(transaction)}")

    items = sorted({
        item
        for transaction in transactions
        for item in transaction
    })

    print("\nTotal Transactions:", len(transactions))
    print("Unique Products:", len(items))
    print("Products:", ", ".join(items))

    pd.DataFrame({
        "transaction_id": [
            f"T{i}"
            for i in range(1, len(transactions) + 1)
        ],
        "items": [
            ", ".join(t)
            for t in transactions
        ]
    }).to_csv(
        OUTPUT_DIR / "transactions.csv",
        index=False
    )

    return transactions


def encode_transactions(transactions):
    heading("TRANSACTION ENCODING")

    encoder = TransactionEncoder()

    encoded_array = encoder.fit(
        transactions
    ).transform(transactions)

    encoded = pd.DataFrame(
        encoded_array,
        columns=encoder.columns_
    )

    encoded.index = [
        f"T{i}"
        for i in range(1, len(transactions) + 1)
    ]

    encoded.index.name = "transaction_id"

    print(encoded.astype(int))

    encoded.astype(int).to_csv(
        OUTPUT_DIR / "encoded_transactions.csv"
    )

    return encoded


def calculate_item_frequency(encoded):
    heading("INDIVIDUAL ITEM FREQUENCY")

    frequency = pd.DataFrame({
        "item": encoded.columns,
        "count": encoded.sum().to_numpy(),
        "support": encoded.mean().to_numpy()
    })

    frequency = frequency.sort_values(
        ["count", "item"],
        ascending=[False, True]
    ).reset_index(drop=True)

    print(frequency.to_string(index=False))

    frequency.to_csv(
        OUTPUT_DIR / "item_frequency.csv",
        index=False
    )

    return frequency


def format_itemset(itemset):
    return ", ".join(sorted(itemset))


def generate_frequent_itemsets(encoded):
    heading("FREQUENT ITEMSET GENERATION")

    frequent = apriori(
        encoded,
        min_support=MIN_SUPPORT,
        use_colnames=True
    )

    frequent["length"] = (
        frequent["itemsets"].apply(len)
    )

    frequent["itemset_name"] = (
        frequent["itemsets"].apply(format_itemset)
    )

    frequent["count"] = (
        frequent["support"] * len(encoded)
    ).round().astype(int)

    frequent = frequent.sort_values(
        ["length", "support", "itemset_name"],
        ascending=[True, False, True]
    ).reset_index(drop=True)

    print("Minimum Support:", MIN_SUPPORT)
    print("Frequent Itemsets:", len(frequent))

    print(
        frequent[
            ["itemset_name", "count", "support", "length"]
        ].to_string(index=False)
    )

    frequent[
        ["itemset_name", "count", "support", "length"]
    ].to_csv(
        OUTPUT_DIR / "frequent_itemsets.csv",
        index=False
    )

    return frequent


def generate_association_rules(frequent):
    heading("ASSOCIATION RULE GENERATION")

    if frequent.empty or frequent["length"].max() < 2:
        raise ValueError(
            "No frequent itemsets available for rule generation."
        )

    rules = association_rules(
        frequent[["support", "itemsets"]],
        metric="confidence",
        min_threshold=MIN_CONFIDENCE
    )

    rules["antecedent"] = (
        rules["antecedents"].apply(format_itemset)
    )

    rules["consequent"] = (
        rules["consequents"].apply(format_itemset)
    )

    rules["rule"] = (
        rules["antecedent"]
        + " -> "
        + rules["consequent"]
    )

    # Round ranking keys to avoid floating-point
    # differences affecting mathematically tied rules.

    rules["lift_rank"] = rules["lift"].round(10)
    rules["confidence_rank"] = (
        rules["confidence"].round(10)
    )

    rules = rules.sort_values(
        ["lift_rank", "confidence_rank", "rule"],
        ascending=[False, False, True]
    ).reset_index(drop=True)

    print("Minimum Confidence:", MIN_CONFIDENCE)
    print("Total Association Rules:", len(rules))

    columns = [
        "rule",
        "antecedent support",
        "consequent support",
        "support",
        "confidence",
        "lift",
        "leverage",
        "conviction"
    ]

    print(
        rules[columns].round(4).to_string(index=False)
    )

    rules[columns].to_csv(
        OUTPUT_DIR / "association_rules.csv",
        index=False
    )

    return rules


def filter_positive_rules(rules):
    heading("POSITIVE ASSOCIATION RULES")

    positive = rules[
        rules["lift"] > 1 + 1e-9
    ].copy()

    columns = [
        "rule",
        "support",
        "confidence",
        "lift"
    ]

    print("Positive Rules:", len(positive))

    print(
        positive[columns]
        .round(4)
        .to_string(index=False)
    )

    positive[columns].to_csv(
        OUTPUT_DIR / "positive_association_rules.csv",
        index=False
    )

    return positive


def calculate_support(transactions, itemset):
    required = set(itemset)

    count = sum(
        required.issubset(set(transaction))
        for transaction in transactions
    )

    return count / len(transactions)


def manual_rule_calculation(
    transactions,
    antecedent,
    consequent
):
    heading("MANUAL ASSOCIATION RULE CALCULATION")

    antecedent = set(antecedent)
    consequent = set(consequent)

    if not antecedent or not consequent:
        raise ValueError(
            "Both itemsets must be nonempty."
        )

    if antecedent & consequent:
        raise ValueError(
            "Antecedent and consequent must be disjoint."
        )

    support_x = calculate_support(
        transactions, antecedent
    )

    support_y = calculate_support(
        transactions, consequent
    )

    support_xy = calculate_support(
        transactions,
        antecedent | consequent
    )

    if support_x == 0 or support_y == 0:
        raise ValueError(
            "Rule contains an itemset with zero support."
        )

    confidence = support_xy / support_x
    lift = confidence / support_y

    leverage = (
        support_xy - support_x * support_y
    )

    if np.isclose(confidence, 1):
        conviction = (
            np.inf if support_y < 1 else np.nan
        )
    else:
        conviction = (
            (1 - support_y)
            / (1 - confidence)
        )

    rule_name = (
        format_itemset(antecedent)
        + " -> "
        + format_itemset(consequent)
    )

    print("Rule:", rule_name)
    print(f"Antecedent Support: {support_x:.4f}")
    print(f"Consequent Support: {support_y:.4f}")
    print(f"Rule Support: {support_xy:.4f}")
    print(f"Confidence: {confidence:.4f}")
    print(f"Lift: {lift:.4f}")
    print(f"Leverage: {leverage:.4f}")
    print(f"Conviction: {conviction:.4f}")

    result = {
        "rule": rule_name,
        "antecedent support": support_x,
        "consequent support": support_y,
        "support": support_xy,
        "confidence": confidence,
        "lift": lift,
        "leverage": leverage,
        "conviction": conviction
    }

    pd.DataFrame([result]).to_csv(
        OUTPUT_DIR / "manual_rule_calculation.csv",
        index=False
    )

    return result


def plot_item_frequency(frequency):
    plt.figure(figsize=(9, 5))

    plt.bar(
        frequency["item"],
        frequency["count"]
    )

    plt.title("Product Purchase Frequency")
    plt.xlabel("Product")
    plt.ylabel("Number of Transactions")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "item_frequency.png",
        dpi=200
    )

    plt.close()


def plot_frequent_itemsets(frequent):
    data = frequent.sort_values("support")

    plt.figure(figsize=(10, 6))

    plt.barh(
        data["itemset_name"],
        data["support"]
    )

    plt.axvline(
        MIN_SUPPORT,
        linestyle="--",
        label="Minimum Support"
    )

    plt.xlabel("Support")
    plt.title("Frequent Itemset Support")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "frequent_itemsets.png",
        dpi=200
    )

    plt.close()


def plot_association_rules(rules):
    if rules.empty:
        return

    plt.figure(figsize=(9, 6))

    scatter = plt.scatter(
        rules["support"],
        rules["confidence"],
        c=rules["lift"],
        s=150,
        cmap="viridis",
        alpha=0.8
    )

    plt.colorbar(scatter, label="Lift")

    plt.xlabel("Support")
    plt.ylabel("Confidence")
    plt.title("Association Rule Evaluation")

    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "support_confidence_lift.png",
        dpi=200
    )

    plt.close()


def plot_top_rules(rules):
    if rules.empty:
        return

    top = rules.head(10).sort_values("lift")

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
        OUTPUT_DIR / "top_association_rules.png",
        dpi=200
    )

    plt.close()


def plot_cooccurrence(encoded):
    numeric = encoded.astype(int)

    cooccurrence = numeric.T.dot(numeric)

    cooccurrence.to_csv(
        OUTPUT_DIR / "item_cooccurrence.csv"
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cooccurrence,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title("Product Co-occurrence Matrix")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "item_cooccurrence.png",
        dpi=200
    )

    plt.close()


def compare_thresholds(encoded):
    heading("THRESHOLD SENSITIVITY ANALYSIS")

    records = []

    for min_support in [0.20, 0.30, 0.40, 0.50]:
        itemsets = apriori(
            encoded,
            min_support=min_support,
            use_colnames=True
        )

        for min_confidence in [0.50, 0.60, 0.80]:
            if (
                itemsets.empty
                or itemsets["itemsets"].apply(len).max() < 2
            ):
                rule_count = 0
            else:
                generated = association_rules(
                    itemsets,
                    metric="confidence",
                    min_threshold=min_confidence
                )

                rule_count = len(generated)

            records.append({
                "minimum_support": min_support,
                "minimum_confidence": min_confidence,
                "frequent_itemsets": len(itemsets),
                "association_rules": rule_count
            })

    comparison = pd.DataFrame(records)

    print(comparison.to_string(index=False))

    comparison.to_csv(
        OUTPUT_DIR / "threshold_comparison.csv",
        index=False
    )

    plt.figure(figsize=(9, 6))

    for confidence, group in comparison.groupby(
        "minimum_confidence"
    ):
        plt.plot(
            group["minimum_support"],
            group["association_rules"],
            marker="o",
            label=f"Confidence = {confidence}"
        )

    plt.xlabel("Minimum Support")
    plt.ylabel("Number of Rules")
    plt.title("Effect of Support and Confidence Thresholds")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "threshold_comparison.png",
        dpi=200
    )

    plt.close()


def verify_results(
    transactions,
    encoded,
    frequent,
    rules,
    positive,
    manual
):
    heading("RESULT VERIFICATION")

    assert len(transactions) == 10
    assert encoded.shape == (10, 5)
    assert len(frequent) == 9
    assert len(rules) == 7
    assert len(positive) == 5

    assert (
        frequent["support"] >= MIN_SUPPORT - 1e-9
    ).all()

    assert (
        rules["confidence"] >= MIN_CONFIDENCE - 1e-9
    ).all()

    selected = rules[
        rules["rule"] == manual["rule"]
    ]

    assert len(selected) == 1

    for metric in [
        "support",
        "confidence",
        "lift",
        "leverage",
        "conviction"
    ]:
        assert np.isclose(
            selected.iloc[0][metric],
            manual[metric]
        )

    print("All 13 built-in assertions passed.")


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sns.set_theme(style="whitegrid")

    heading("ASSOCIATION RULE MINING")

    transactions = load_transactions()

    encoded = encode_transactions(transactions)

    frequency = calculate_item_frequency(encoded)

    frequent = generate_frequent_itemsets(encoded)

    rules = generate_association_rules(frequent)

    positive = filter_positive_rules(rules)

    manual = manual_rule_calculation(
        transactions,
        ["Bread"],
        ["Butter"]
    )

    plot_item_frequency(frequency)

    plot_frequent_itemsets(frequent)

    plot_association_rules(rules)

    plot_top_rules(rules)

    plot_cooccurrence(encoded)

    compare_thresholds(encoded)

    verify_results(
        transactions,
        encoded,
        frequent,
        rules,
        positive,
        manual
    )

    summary = pd.DataFrame([{
        "transactions": len(transactions),
        "unique_items": encoded.shape[1],
        "minimum_support": MIN_SUPPORT,
        "minimum_confidence": MIN_CONFIDENCE,
        "frequent_itemsets": len(frequent),
        "association_rules": len(rules),
        "positive_rules": len(positive)
    }])

    summary.to_csv(
        OUTPUT_DIR / "experiment_summary.csv",
        index=False
    )

    heading("EXPERIMENT SUMMARY")

    print(summary.to_string(index=False))

    if not rules.empty:
        print("\nHighest Lift Rule:", rules.iloc[0]["rule"])
        print(f"Highest Lift: {rules.iloc[0]['lift']:.4f}")

    print("\nAssociation rule mining completed.")
    print("Output Directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
