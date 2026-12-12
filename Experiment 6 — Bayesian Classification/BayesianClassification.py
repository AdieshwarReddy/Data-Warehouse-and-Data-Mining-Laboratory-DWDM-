"""
Experiment 6: Bayesian Classification

Features:
- Bayes' theorem demonstration
- Gaussian Naive Bayes from scratch
- Scikit-learn GaussianNB comparison
- Prior and posterior probabilities
- Classification metrics
- Confusion matrices
- Sample prediction
- CSV reports and visualizations
"""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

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
VAR_SMOOTHING = 1e-9


def heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# Bayes' theorem demonstration

def demonstrate_bayes_theorem():

    heading("BAYES THEOREM DEMONSTRATION")

    p_spam = 0.4
    p_not_spam = 0.6

    p_offer_given_spam = 0.7
    p_offer_given_not_spam = 0.1

    evidence = (
        p_offer_given_spam * p_spam
        + p_offer_given_not_spam * p_not_spam
    )

    posterior_spam = (
        p_offer_given_spam * p_spam
    ) / evidence

    posterior_not_spam = (
        p_offer_given_not_spam * p_not_spam
    ) / evidence

    print("Prior Probability of Spam:", p_spam)

    print(
        "Evidence:",
        round(evidence, 6)
    )

    print(
        "Posterior Probability of Spam:",
        round(posterior_spam, 6)
    )

    print(
        "Posterior Probability of Not Spam:",
        round(posterior_not_spam, 6)
    )

    predicted_class = (
        "Spam"
        if posterior_spam > posterior_not_spam
        else "Not Spam"
    )

    print("Predicted Class:", predicted_class)

    result = {
        "prior_spam": p_spam,
        "prior_not_spam": p_not_spam,
        "evidence": evidence,
        "posterior_spam": posterior_spam,
        "posterior_not_spam": posterior_not_spam,
        "predicted_class": predicted_class
    }

    pd.DataFrame([result]).to_csv(
        OUTPUT_DIR / "bayes_theorem_example.csv",
        index=False
    )

    return result


# Gaussian Naive Bayes from scratch

class GaussianNaiveBayesScratch:

    def __init__(self, var_smoothing=1e-9):

        if var_smoothing <= 0:
            raise ValueError(
                "Variance smoothing must be positive."
            )

        self.var_smoothing = var_smoothing

        self.classes_ = None
        self.class_prior_ = None
        self.theta_ = None
        self.var_ = None
        self.epsilon_ = None


    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError(
                "X must be a two-dimensional array."
            )

        if y.ndim != 1:
            raise ValueError(
                "y must be a one-dimensional array."
            )

        if len(X) == 0 or len(X) != len(y):
            raise ValueError(
                "Invalid training dataset."
            )

        if not np.isfinite(X).all():
            raise ValueError(
                "Input contains invalid values."
            )

        self.classes_ = np.unique(y)

        n_samples, n_features = X.shape
        n_classes = len(self.classes_)

        self.n_features_in_ = n_features

        self.theta_ = np.zeros(
            (n_classes, n_features)
        )

        self.var_ = np.zeros(
            (n_classes, n_features)
        )

        self.class_prior_ = np.zeros(
            n_classes
        )

        self.epsilon_ = max(
            self.var_smoothing
            * np.var(X, axis=0).max(),
            np.finfo(float).eps
        )

        for index, class_label in enumerate(
            self.classes_
        ):

            X_class = X[y == class_label]

            self.theta_[index] = (
                X_class.mean(axis=0)
            )

            self.var_[index] = (
                X_class.var(axis=0)
                + self.epsilon_
            )

            self.class_prior_[index] = (
                len(X_class) / n_samples
            )

        return self


    def joint_log_likelihood(self, X):

        if self.classes_ is None:
            raise ValueError(
                "Model must be trained first."
            )

        X = np.asarray(X, dtype=float)

        if (
            X.ndim != 2
            or X.shape[1] != self.n_features_in_
        ):
            raise ValueError(
                "Invalid input dimensions."
            )

        if not np.isfinite(X).all():
            raise ValueError(
                "Input contains invalid values."
            )

        difference = (
            X[:, np.newaxis, :]
            - self.theta_[np.newaxis, :, :]
        )

        log_density = -0.5 * (
            np.log(2 * np.pi * self.var_)
            + difference ** 2 / self.var_
        )

        log_likelihood = log_density.sum(
            axis=2
        )

        log_prior = np.log(
            self.class_prior_
        )

        return log_likelihood + log_prior


    def predict_proba(self, X):

        scores = self.joint_log_likelihood(X)

        # Stable probability normalization

        shifted_scores = (
            scores
            - scores.max(
                axis=1,
                keepdims=True
            )
        )

        probabilities = np.exp(
            shifted_scores
        )

        probabilities /= probabilities.sum(
            axis=1,
            keepdims=True
        )

        return probabilities


    def predict(self, X):

        scores = self.joint_log_likelihood(X)

        indices = np.argmax(
            scores,
            axis=1
        )

        return self.classes_[indices]


    def score(self, X, y):

        predictions = self.predict(X)

        return np.mean(
            predictions == np.asarray(y)
        )


# Load Wine dataset

def load_dataset():

    heading("WINE DATASET")

    wine = load_wine()

    X = wine.data
    y = wine.target

    feature_names = list(
        wine.feature_names
    )

    class_names = list(
        wine.target_names
    )

    dataframe = pd.DataFrame(
        X,
        columns=feature_names
    )

    dataframe["target"] = y

    dataframe["class_name"] = [
        class_names[label]
        for label in y
    ]

    print("Dataset Shape:", X.shape)
    print("Total Samples:", len(X))
    print("Input Features:", X.shape[1])
    print("Classes:", len(class_names))

    print("\nFirst Five Records:")
    print(dataframe.head())

    print("\nMissing Values:")
    print(dataframe.isnull().sum())

    print("\nClass Distribution:")
    print(
        dataframe["class_name"].value_counts()
    )

    dataframe.to_csv(
        OUTPUT_DIR / "wine_dataset.csv",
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


# Display model parameters

def display_parameters(
    model,
    feature_names,
    class_names
):

    heading("GAUSSIAN NAIVE BAYES PARAMETERS")

    records = []

    for index, class_label in enumerate(
        model.classes_
    ):

        class_name = class_names[class_label]

        prior = model.class_prior_[index]

        print(f"\nClass: {class_name}")
        print(f"Prior Probability: {prior:.6f}")

        for feature_index, feature in enumerate(
            feature_names
        ):

            records.append({
                "class": class_name,
                "prior": prior,
                "feature": feature,
                "mean": model.theta_[
                    index, feature_index
                ],
                "variance": model.var_[
                    index, feature_index
                ]
            })

    parameters = pd.DataFrame(records)

    print("\nModel Parameters:")
    print(
        parameters.round(6).to_string(index=False)
    )

    parameters.to_csv(
        OUTPUT_DIR / "model_parameters.csv",
        index=False
    )


# Evaluate model performance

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

    accuracy = accuracy_score(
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
        "training_accuracy": model.score(
            X_train,
            y_train
        ),
        "testing_accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "correct_predictions": int(
            np.sum(predictions == y_test)
        ),
        "incorrect_predictions": int(
            np.sum(predictions != y_test)
        )
    }

    for key, value in result.items():

        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.6f}")

        else:
            print(f"{key}: {value}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(report)

    filename = model_name.lower().replace(
        " ", "_"
    )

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


# Visualize class distribution

def visualize_dataset(dataframe):

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=dataframe,
        x="class_name"
    )

    plt.title("Wine Dataset Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of Samples")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "class_distribution.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(9, 6))

    sns.scatterplot(
        data=dataframe,
        x="alcohol",
        y="flavanoids",
        hue="class_name"
    )

    plt.title("Wine Feature Distribution")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "feature_distribution.png",
        dpi=200
    )

    plt.close()


# Visualize prior probabilities

def plot_prior_probabilities(
    model,
    class_names
):

    plt.figure(figsize=(8, 5))

    plt.bar(
        class_names,
        model.class_prior_
    )

    plt.title("Training Class Prior Probabilities")
    plt.xlabel("Class")
    plt.ylabel("Prior Probability")
    plt.ylim(0, 1)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "prior_probabilities.png",
        dpi=200
    )

    plt.close()


# Compare model performance

def compare_models(results):

    heading("MODEL COMPARISON")

    dataframe = pd.DataFrame(results)

    print(
        dataframe.round(6).to_string(index=False)
    )

    dataframe.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    dataframe.set_index("model")[
        [
            "training_accuracy",
            "testing_accuracy",
            "macro_f1"
        ]
    ].plot(
        kind="bar",
        figsize=(9, 6)
    )

    plt.title("Gaussian Naive Bayes Comparison")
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


# Demonstrate sample prediction

def predict_sample(
    models,
    sample,
    feature_names,
    class_names
):

    heading("SAMPLE CLASSIFICATION")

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

        print(f"\nModel: {name}")

        print(
            "Predicted Class:",
            class_names[prediction]
        )

        record = {
            "model": name,
            "predicted_class": class_names[
                prediction
            ]
        }

        for label, probability in zip(
            model.classes_,
            probabilities
        ):

            class_name = class_names[label]

            print(
                f"{class_name}: "
                f"{probability:.10e}"
            )

            record[
                f"probability_{class_name}"
            ] = probability

        records.append(record)

    pd.DataFrame(records).to_csv(
        OUTPUT_DIR / "sample_predictions.csv",
        index=False
    )

    model = models["Scratch"]

    probabilities = model.predict_proba(
        sample
    )[0]

    plt.figure(figsize=(8, 5))

    plt.bar(
        class_names,
        probabilities
    )

    plt.title("Sample Posterior Probabilities")
    plt.ylabel("Probability")
    plt.ylim(0, 1.05)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "posterior_probabilities.png",
        dpi=200
    )

    plt.close()


# Verify scratch and library implementations

def verify_models(
    scratch_model,
    sklearn_model,
    X_test,
    bayes_result
):

    heading("RESULT VERIFICATION")

    scratch_predictions = (
        scratch_model.predict(X_test)
    )

    sklearn_predictions = (
        sklearn_model.predict(X_test)
    )

    scratch_probabilities = (
        scratch_model.predict_proba(X_test)
    )

    sklearn_probabilities = (
        sklearn_model.predict_proba(X_test)
    )

    assert np.isclose(
        bayes_result["posterior_spam"],
        14 / 17
    )

    assert np.isclose(
        scratch_model.class_prior_.sum(),
        1.0
    )

    assert np.allclose(
        scratch_model.class_prior_,
        sklearn_model.class_prior_
    )

    assert np.allclose(
        scratch_model.theta_,
        sklearn_model.theta_
    )

    assert np.allclose(
        scratch_model.var_,
        sklearn_model.var_
    )

    assert np.array_equal(
        scratch_predictions,
        sklearn_predictions
    )

    assert np.isfinite(
        scratch_probabilities
    ).all()

    assert np.all(
        scratch_probabilities >= 0
    )

    assert np.allclose(
        scratch_probabilities.sum(axis=1),
        1.0
    )

    assert np.allclose(
        scratch_probabilities,
        sklearn_probabilities,
        atol=1e-8
    )

    print("All 10 built-in assertions passed.")

    print(
        "Scratch and Scikit-learn predictions match."
    )

    print(
        "Posterior probabilities are consistent."
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sns.set_theme(style="whitegrid")

    heading("BAYESIAN CLASSIFICATION")

    bayes_result = demonstrate_bayes_theorem()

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

    scratch_model = GaussianNaiveBayesScratch(
        var_smoothing=VAR_SMOOTHING
    )

    scratch_model.fit(
        X_train,
        y_train
    )

    sklearn_model = GaussianNB(
        var_smoothing=VAR_SMOOTHING
    )

    sklearn_model.fit(
        X_train,
        y_train
    )

    models = {
        "Scratch": scratch_model,
        "Scikit Learn": sklearn_model
    }

    display_parameters(
        scratch_model,
        feature_names,
        class_names
    )

    results = []

    prediction_dataframe = pd.DataFrame(
        X_test,
        columns=feature_names
    )

    prediction_dataframe["actual_class"] = y_test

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

        prefix = name.lower().replace(" ", "_")

        prediction_dataframe[
            f"{prefix}_prediction"
        ] = predictions

        probabilities = model.predict_proba(
            X_test
        )

        for index, label in enumerate(
            model.classes_
        ):

            prediction_dataframe[
                f"{prefix}_probability_{label}"
            ] = probabilities[:, index]

    prediction_dataframe.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False
    )

    compare_models(results)

    visualize_dataset(dataframe)

    plot_prior_probabilities(
        scratch_model,
        class_names
    )

    # Demonstration using a known dataset sample

    predict_sample(
        models,
        X[:1],
        feature_names,
        class_names
    )

    verify_models(
        scratch_model,
        sklearn_model,
        X_test,
        bayes_result
    )

    heading("EXPERIMENT COMPLETED")

    print("Output Directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
