"""
Experiment 5: Classification Using Decision Trees

Features:
- Iris dataset classification
- Gini and entropy criteria
- Model performance comparison
- Confusion matrices
- Cross-validation
- Maximum depth analysis
- Feature importance
- Decision tree visualization
- Sample prediction
"""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree,
    export_text
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

RANDOM_STATE = 42


def heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# Calculate entropy from class counts

def calculate_entropy(counts):
    counts = np.asarray(counts, dtype=float)

    if np.any(counts < 0):
        raise ValueError("Counts cannot be negative.")

    total = counts.sum()

    if total == 0:
        return 0.0

    probabilities = counts / total

    probabilities = probabilities[
        probabilities > 0
    ]

    return float(
        -np.sum(
            probabilities * np.log2(probabilities)
        )
    )


# Calculate Gini impurity

def calculate_gini(counts):
    counts = np.asarray(counts, dtype=float)

    if np.any(counts < 0):
        raise ValueError("Counts cannot be negative.")

    total = counts.sum()

    if total == 0:
        return 0.0

    probabilities = counts / total

    return float(
        1 - np.sum(probabilities ** 2)
    )


# Demonstrate impurity calculations

def demonstrate_impurity():
    heading("ENTROPY AND GINI IMPURITY")

    parent = [6, 4]
    left = [5, 0]
    right = [1, 4]

    parent_entropy = calculate_entropy(parent)
    parent_gini = calculate_gini(parent)

    weighted_entropy = (
        0.5 * calculate_entropy(left)
        + 0.5 * calculate_entropy(right)
    )

    weighted_gini = (
        0.5 * calculate_gini(left)
        + 0.5 * calculate_gini(right)
    )

    information_gain = (
        parent_entropy - weighted_entropy
    )

    gini_reduction = (
        parent_gini - weighted_gini
    )

    result = {
        "parent_entropy": parent_entropy,
        "parent_gini": parent_gini,
        "weighted_child_entropy": weighted_entropy,
        "weighted_child_gini": weighted_gini,
        "information_gain": information_gain,
        "gini_reduction": gini_reduction
    }

    for key, value in result.items():
        print(f"{key}: {value:.6f}")

    pd.DataFrame([result]).to_csv(
        OUTPUT_DIR / "impurity_calculations.csv",
        index=False
    )

    return result


# Load Iris dataset

def load_dataset():
    heading("IRIS DATASET")

    iris = load_iris()

    X = iris.data
    y = iris.target

    feature_names = list(iris.feature_names)
    class_names = list(iris.target_names)

    dataframe = pd.DataFrame(
        X,
        columns=feature_names
    )

    dataframe["target"] = y

    dataframe["species"] = [
        class_names[label]
        for label in y
    ]

    print("Dataset Shape:", X.shape)
    print("Total Samples:", len(X))
    print("Features:", X.shape[1])
    print("Classes:", len(class_names))

    print("\nFirst Five Records:")
    print(dataframe.head())

    print("\nMissing Values:")
    print(dataframe.isnull().sum())

    print("\nClass Distribution:")
    print(dataframe["species"].value_counts())

    dataframe.to_csv(
        OUTPUT_DIR / "iris_dataset.csv",
        index=False
    )

    dataframe.describe().to_csv(
        OUTPUT_DIR / "dataset_statistics.csv"
    )

    return (
        X,
        y,
        feature_names,
        class_names,
        dataframe
    )


# Split dataset

def split_dataset(X, y):
    heading("TRAIN-TEST SPLITTING")

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=y
        )
    )

    print("Training Samples:", len(X_train))
    print("Testing Samples:", len(X_test))

    print(
        "Training Class Distribution:",
        np.bincount(y_train)
    )

    print(
        "Testing Class Distribution:",
        np.bincount(y_test)
    )

    return X_train, X_test, y_train, y_test


# Train decision tree

def train_model(
    X_train,
    y_train,
    criterion="gini",
    max_depth=None
):
    model = DecisionTreeClassifier(
        criterion=criterion,
        splitter="best",
        max_depth=max_depth,
        random_state=RANDOM_STATE
    )

    model.fit(X_train, y_train)

    return model


# Evaluate classification performance

def evaluate_model(
    model,
    model_name,
    X_train,
    y_train,
    X_test,
    y_test,
    class_names
):
    heading(f"MODEL EVALUATION: {model_name}")

    predictions = model.predict(X_test)

    training_accuracy = model.score(
        X_train,
        y_train
    )

    testing_accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1, 2]
    )

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2],
        target_names=class_names,
        zero_division=0
    )

    result = {
        "model": model_name,
        "criterion": model.criterion,
        "tree_depth": model.get_depth(),
        "leaf_nodes": model.get_n_leaves(),
        "total_nodes": model.tree_.node_count,
        "training_accuracy": training_accuracy,
        "testing_accuracy": testing_accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1
    }

    for key, value in result.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")

        else:
            print(f"{key}: {value}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(report)

    filename = model_name.lower().replace(" ", "_")

    with open(
        OUTPUT_DIR / f"{filename}_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names
    ).to_csv(
        OUTPUT_DIR / f"{filename}_confusion_matrix.csv"
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{filename}_confusion_matrix.png",
        dpi=200
    )

    plt.close()

    return result, predictions


# Visualize trained decision tree

def visualize_tree(
    model,
    model_name,
    feature_names,
    class_names
):
    filename = model_name.lower().replace(" ", "_")

    plt.figure(figsize=(20, 12))

    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=9
    )

    plt.title(f"{model_name} Decision Tree")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{filename}_tree.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    rules = export_text(
        model,
        feature_names=feature_names
    )

    with open(
        OUTPUT_DIR / f"{filename}_rules.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(rules)


# Compare maximum depth configurations

def analyze_tree_depth(X_train, y_train):
    heading("MAXIMUM DEPTH ANALYSIS")

    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    records = []

    for depth in range(1, 11):

        model = DecisionTreeClassifier(
            criterion="gini",
            max_depth=depth,
            random_state=RANDOM_STATE
        )

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cross_validation,
            scoring="accuracy",
            error_score="raise"
        )

        model.fit(X_train, y_train)

        records.append({
            "max_depth": depth,
            "training_accuracy": model.score(
                X_train,
                y_train
            ),
            "mean_cv_accuracy": scores.mean(),
            "std_cv_accuracy": scores.std(),
            "actual_tree_depth": model.get_depth(),
            "leaf_nodes": model.get_n_leaves()
        })

    comparison = pd.DataFrame(records)

    # Prefer the smaller depth when scores tie.

    ranked = comparison.sort_values(
        ["mean_cv_accuracy", "max_depth"],
        ascending=[False, True]
    )

    best_depth = int(
        ranked.iloc[0]["max_depth"]
    )

    print(
        comparison.round(4).to_string(index=False)
    )

    print("\nSelected Maximum Depth:", best_depth)

    comparison.to_csv(
        OUTPUT_DIR / "depth_comparison.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))

    plt.plot(
        comparison["max_depth"],
        comparison["training_accuracy"],
        marker="o",
        label="Training Accuracy"
    )

    plt.errorbar(
        comparison["max_depth"],
        comparison["mean_cv_accuracy"],
        yerr=comparison["std_cv_accuracy"],
        marker="s",
        capsize=3,
        label="Cross-Validation Accuracy"
    )

    plt.axvline(
        best_depth,
        linestyle="--",
        label=f"Selected Depth = {best_depth}"
    )

    plt.xlabel("Maximum Tree Depth")
    plt.ylabel("Accuracy")
    plt.title("Decision Tree Depth Analysis")
    plt.xticks(range(1, 11))
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "depth_analysis.png",
        dpi=200
    )

    plt.close()

    return best_depth


# Compare feature importance

def analyze_feature_importance(
    models,
    feature_names
):
    heading("FEATURE IMPORTANCE")

    importance = pd.DataFrame({
        "feature": feature_names
    })

    for name, model in models.items():

        importance[name] = (
            model.feature_importances_
        )

    print(
        importance.round(4).to_string(index=False)
    )

    importance.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False
    )

    importance.set_index("feature").plot(
        kind="barh",
        figsize=(10, 6)
    )

    plt.title("Decision Tree Feature Importance")
    plt.xlabel("Normalized Importance")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "feature_importance.png",
        dpi=200
    )

    plt.close()


# Visualize dataset

def visualize_dataset(dataframe):
    plt.figure(figsize=(9, 6))

    sns.scatterplot(
        data=dataframe,
        x="petal length (cm)",
        y="petal width (cm)",
        hue="species"
    )

    plt.title("Iris Petal Measurements")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "iris_distribution.png",
        dpi=200
    )

    plt.close()


# Compare trained models

def compare_models(results):
    heading("MODEL PERFORMANCE COMPARISON")

    comparison = pd.DataFrame(results)

    print(
        comparison.round(4).to_string(index=False)
    )

    comparison.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    comparison.set_index("model")[
        [
            "training_accuracy",
            "testing_accuracy",
            "macro_f1"
        ]
    ].plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.title("Decision Tree Model Comparison")
    plt.ylabel("Score")
    plt.ylim(0, 1.1)
    plt.xticks(rotation=0)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "model_comparison.png",
        dpi=200
    )

    plt.close()


# Predict sample flower species

def predict_sample(
    models,
    feature_names,
    class_names
):
    heading("SAMPLE CLASSIFICATION")

    sample = np.array([
        [5.1, 3.5, 1.4, 0.2]
    ])

    print("Sample Measurements:")

    for feature, value in zip(
        feature_names,
        sample[0]
    ):
        print(f"{feature}: {value}")

    records = []

    for name, model in models.items():

        prediction = model.predict(sample)[0]

        probabilities = model.predict_proba(
            sample
        )[0]

        species = class_names[prediction]

        print(f"\n{name}")
        print("Predicted Species:", species)

        record = {
            "model": name,
            "predicted_species": species
        }

        for class_id, probability in zip(
            model.classes_,
            probabilities
        ):
            class_name = class_names[class_id]

            print(
                f"{class_name}: "
                f"{probability:.4f}"
            )

            record[
                f"probability_{class_name}"
            ] = probability

        records.append(record)

    pd.DataFrame(records).to_csv(
        OUTPUT_DIR / "sample_predictions.csv",
        index=False
    )


# Verify important properties

def verify_results(
    X,
    X_train,
    X_test,
    y_train,
    y_test,
    models,
    impurity
):
    heading("RESULT VERIFICATION")

    assert X.shape == (150, 4)

    assert len(X_train) == 120
    assert len(X_test) == 30

    assert np.array_equal(
        np.bincount(y_train),
        [40, 40, 40]
    )

    assert np.array_equal(
        np.bincount(y_test),
        [10, 10, 10]
    )

    assert np.isclose(
        impurity["parent_gini"],
        0.48
    )

    assert np.isclose(
        impurity["information_gain"],
        0.609986547
    )

    for model in models.values():

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(
            X_test
        )

        assert len(predictions) == len(y_test)

        assert np.isfinite(probabilities).all()

        assert np.allclose(
            probabilities.sum(axis=1),
            1.0
        )

        assert np.isclose(
            model.feature_importances_.sum(),
            1.0
        )

        assert (
            confusion_matrix(
                y_test,
                predictions
            ).sum() == len(y_test)
        )

    print("All built-in assertions passed.")


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sns.set_theme(style="whitegrid")

    heading("DECISION TREE CLASSIFICATION")

    impurity = demonstrate_impurity()

    (
        X,
        y,
        feature_names,
        class_names,
        dataframe
    ) = load_dataset()

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = split_dataset(X, y)

    # Select depth using training data only.

    best_depth = analyze_tree_depth(
        X_train,
        y_train
    )

    gini_model = train_model(
        X_train,
        y_train,
        criterion="gini"
    )

    entropy_model = train_model(
        X_train,
        y_train,
        criterion="entropy"
    )

    selected_model = train_model(
        X_train,
        y_train,
        criterion="gini",
        max_depth=best_depth
    )

    models = {
        "Gini": gini_model,
        "Entropy": entropy_model,
        "Selected Depth": selected_model
    }

    results = []

    prediction_dataframe = pd.DataFrame(
        X_test,
        columns=feature_names
    )

    prediction_dataframe["actual_species"] = [
        class_names[label]
        for label in y_test
    ]

    for name, model in models.items():

        result, predictions = evaluate_model(
            model,
            name,
            X_train,
            y_train,
            X_test,
            y_test,
            class_names
        )

        results.append(result)

        prediction_dataframe[
            name.lower().replace(" ", "_")
            + "_prediction"
        ] = [
            class_names[label]
            for label in predictions
        ]

        visualize_tree(
            model,
            name,
            feature_names,
            class_names
        )

    prediction_dataframe.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False
    )

    compare_models(results)

    analyze_feature_importance(
        models,
        feature_names
    )

    visualize_dataset(dataframe)

    predict_sample(
        models,
        feature_names,
        class_names
    )

    verify_results(
        X,
        X_train,
        X_test,
        y_train,
        y_test,
        models,
        impurity
    )

    heading("EXPERIMENT COMPLETED")

    print("Selected Maximum Depth:", best_depth)
    print("Output Directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
