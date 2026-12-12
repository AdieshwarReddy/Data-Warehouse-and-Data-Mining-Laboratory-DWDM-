"""
Experiment 1: Data Preprocessing Techniques

Demonstrates:
- Data inspection
- Duplicate removal
- Missing value imputation
- Text cleaning
- IQR outlier detection
- Min-Max normalization
- Standardization
- Label encoding
- One-hot encoding
- Discretization
- Data visualization
"""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import (
    MinMaxScaler,
    StandardScaler,
    LabelEncoder
)


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "student_data.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

NUMERICAL_COLUMNS = [
    "Age",
    "Marks",
    "Attendance"
]

CATEGORICAL_COLUMNS = [
    "Gender",
    "Department"
]


def heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# Load dataset

def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    dataframe = pd.read_csv(DATASET_PATH)

    required_columns = {
        "Student_ID",
        "Name",
        "Age",
        "Gender",
        "Department",
        "Marks",
        "Attendance"
    }

    if not required_columns.issubset(
        dataframe.columns
    ):
        raise ValueError(
            "Dataset is missing required columns."
        )

    return dataframe


# Inspect dataset

def inspect_dataset(dataframe):
    heading("ORIGINAL DATASET")

    print(dataframe.to_string(index=False))

    print("\nDataset Shape:", dataframe.shape)

    print("\nData Types:")
    print(dataframe.dtypes)

    print("\nMissing Values:")
    print(dataframe.isnull().sum())

    print(
        "\nTotal Missing Values:",
        dataframe.isnull().sum().sum()
    )

    print(
        "Duplicate Records:",
        dataframe.duplicated().sum()
    )

    print("\nStatistical Summary:")
    print(dataframe.describe())


# Remove duplicate records

def remove_duplicates(dataframe):
    heading("DUPLICATE REMOVAL")

    before = len(dataframe)

    cleaned = (
        dataframe
        .drop_duplicates()
        .reset_index(drop=True)
    )

    after = len(cleaned)

    print("Records Before:", before)
    print("Records After:", after)
    print("Duplicates Removed:", before - after)

    return cleaned


# Correct text formatting

def clean_text(dataframe):
    heading("TEXT STANDARDIZATION")

    dataframe = dataframe.copy()

    dataframe["Name"] = (
        dataframe["Name"]
        .astype("string")
        .str.strip()
        .str.title()
    )

    dataframe["Gender"] = (
        dataframe["Gender"]
        .astype("string")
        .str.strip()
        .str.title()
    )

    dataframe["Department"] = (
        dataframe["Department"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    for column in CATEGORICAL_COLUMNS:
        dataframe[column] = dataframe[column].replace(
            "", pd.NA
        )

        print(
            f"{column}:",
            dataframe[column].dropna().unique()
        )

    return dataframe


# Handle missing values

def handle_missing_values(dataframe):
    heading("MISSING VALUE HANDLING")

    dataframe = dataframe.copy()

    records = []

    for column in NUMERICAL_COLUMNS:
        dataframe[column] = pd.to_numeric(
            dataframe[column],
            errors="coerce"
        )

        dataframe[column] = dataframe[column].replace(
            [np.inf, -np.inf],
            np.nan
        )

        missing_count = (
            dataframe[column].isna().sum()
        )

        median = dataframe[column].median()

        if pd.isna(median):
            raise ValueError(
                f"No valid numerical values in {column}"
            )

        dataframe[column] = (
            dataframe[column].fillna(median)
        )

        records.append({
            "column": column,
            "method": "Median",
            "missing_values": missing_count,
            "replacement": median
        })

        print(
            f"{column}: "
            f"Filled {missing_count} missing value(s) "
            f"using median {median}"
        )

    for column in CATEGORICAL_COLUMNS:
        missing_count = (
            dataframe[column].isna().sum()
        )

        modes = dataframe[column].mode()

        if modes.empty:
            raise ValueError(
                f"No valid categories in {column}"
            )

        mode = modes.iloc[0]

        dataframe[column] = (
            dataframe[column].fillna(mode)
        )

        records.append({
            "column": column,
            "method": "Mode",
            "missing_values": missing_count,
            "replacement": mode
        })

        print(
            f"{column}: "
            f"Filled {missing_count} missing value(s) "
            f"using mode {mode}"
        )

    pd.DataFrame(records).to_csv(
        OUTPUT_DIR / "imputation_summary.csv",
        index=False
    )

    print(
        "\nRemaining Missing Values:",
        dataframe.isna().sum().sum()
    )

    return dataframe


# Detect and treat age outliers

def treat_outliers(dataframe):
    heading("OUTLIER DETECTION USING IQR")

    dataframe = dataframe.copy()

    column = "Age"

    q1 = dataframe[column].quantile(0.25)
    q3 = dataframe[column].quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outlier_mask = (
        (dataframe[column] < lower_bound)
        | (dataframe[column] > upper_bound)
    )

    outliers = dataframe.loc[
        outlier_mask
    ].copy()

    print("Q1:", q1)
    print("Q3:", q3)
    print("IQR:", iqr)
    print("Lower Bound:", lower_bound)
    print("Upper Bound:", upper_bound)
    print("Potential Outliers:", len(outliers))

    if not outliers.empty:
        print("\nDetected Outliers:")
        print(outliers.to_string(index=False))

    dataframe[column] = dataframe[column].clip(
        lower=lower_bound,
        upper=upper_bound
    )

    outliers["Treated_Age"] = dataframe.loc[
        outlier_mask, column
    ]

    outliers.to_csv(
        OUTPUT_DIR / "detected_outliers.csv",
        index=False
    )

    pd.DataFrame([{
        "feature": column,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "outlier_count": len(outliers)
    }]).to_csv(
        OUTPUT_DIR / "outlier_summary.csv",
        index=False
    )

    return dataframe


# Min-Max normalization

def normalize_data(dataframe):
    heading("MIN-MAX NORMALIZATION")

    normalized = dataframe.copy()

    scaler = MinMaxScaler()

    normalized[NUMERICAL_COLUMNS] = (
        scaler.fit_transform(
            dataframe[NUMERICAL_COLUMNS]
        )
    )

    print(
        normalized[
            ["Student_ID"] + NUMERICAL_COLUMNS
        ].round(4).to_string(index=False)
    )

    normalized.to_csv(
        OUTPUT_DIR / "normalized_data.csv",
        index=False
    )

    return normalized


# Standardization

def standardize_data(dataframe):
    heading("Z-SCORE STANDARDIZATION")

    standardized = dataframe.copy()

    scaler = StandardScaler()

    standardized[NUMERICAL_COLUMNS] = (
        scaler.fit_transform(
            dataframe[NUMERICAL_COLUMNS]
        )
    )

    print(
        standardized[
            ["Student_ID"] + NUMERICAL_COLUMNS
        ].round(4).to_string(index=False)
    )

    print("\nTransformed Feature Means:")

    print(
        standardized[NUMERICAL_COLUMNS]
        .mean()
        .round(6)
    )

    print("\nPopulation Standard Deviations:")

    print(
        standardized[NUMERICAL_COLUMNS]
        .std(ddof=0)
        .round(6)
    )

    standardized.to_csv(
        OUTPUT_DIR / "standardized_data.csv",
        index=False
    )

    return standardized


# Label encoding demonstration

def label_encode_data(dataframe):
    heading("LABEL ENCODING")

    encoded = dataframe.copy()

    mappings = []

    for column in CATEGORICAL_COLUMNS:
        encoder = LabelEncoder()

        encoded[column + "_Label"] = (
            encoder.fit_transform(
                dataframe[column]
            )
        )

        print(f"\n{column} Mapping:")

        for index, category in enumerate(
            encoder.classes_
        ):
            print(f"{category} -> {index}")

            mappings.append({
                "feature": column,
                "category": category,
                "encoded_value": index
            })

    encoded.to_csv(
        OUTPUT_DIR / "label_encoded_data.csv",
        index=False
    )

    pd.DataFrame(mappings).to_csv(
        OUTPUT_DIR / "encoding_mappings.csv",
        index=False
    )

    return encoded


# One-hot encoding

def one_hot_encode_data(dataframe):
    heading("ONE-HOT ENCODING")

    encoded = pd.get_dummies(
        dataframe,
        columns=CATEGORICAL_COLUMNS,
        dtype=int
    )

    print(encoded.head().to_string(index=False))

    encoded.to_csv(
        OUTPUT_DIR / "one_hot_encoded_data.csv",
        index=False
    )

    return encoded


# Discretize marks

def discretize_marks(dataframe):
    heading("DATA DISCRETIZATION")

    dataframe = dataframe.copy()

    dataframe["Performance"] = pd.cut(
        dataframe["Marks"],
        bins=[-np.inf, 60, 80, np.inf],
        labels=["Low", "Medium", "High"],
        right=False
    )

    print(
        dataframe[
            ["Name", "Marks", "Performance"]
        ].to_string(index=False)
    )

    print("\nPerformance Distribution:")

    print(
        dataframe["Performance"].value_counts()
    )

    dataframe.to_csv(
        OUTPUT_DIR / "discretized_data.csv",
        index=False
    )

    return dataframe


# Generate final transformed dataset

def create_final_dataset(
    cleaned,
    normalized,
    discretized
):
    heading("FINAL PREPROCESSED DATASET")

    final_data = cleaned.copy()

    final_data[NUMERICAL_COLUMNS] = (
        normalized[NUMERICAL_COLUMNS]
    )

    final_data = pd.get_dummies(
        final_data,
        columns=CATEGORICAL_COLUMNS,
        dtype=int
    )

    final_data["Performance"] = (
        discretized["Performance"]
    )

    final_data.to_csv(
        OUTPUT_DIR / "final_preprocessed_data.csv",
        index=False
    )

    print(final_data.head().to_string(index=False))

    print("\nFinal Shape:", final_data.shape)

    return final_data


# Missing value visualization

def plot_missing_values(original, cleaned):
    comparison = pd.DataFrame({
        "Before": original.isna().sum(),
        "After": cleaned.isna().sum()
    })

    ax = comparison.plot(
        kind="bar",
        figsize=(10, 6)
    )

    ax.set_title(
        "Missing Values Before and After Preprocessing"
    )

    ax.set_ylabel("Missing Values")

    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "missing_values_comparison.png",
        dpi=200
    )

    plt.close()


# Outlier visualization

def plot_outliers(before, after):
    comparison = pd.DataFrame({
        "Before Treatment": before["Age"],
        "After Treatment": after["Age"]
    })

    plt.figure(figsize=(8, 6))

    sns.boxplot(data=comparison)

    plt.title("Age Outlier Treatment")
    plt.ylabel("Age")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "outlier_comparison.png",
        dpi=200
    )

    plt.close()


# Scaling visualization

def plot_scaling(
    cleaned,
    normalized,
    standardized
):
    for column in NUMERICAL_COLUMNS:
        figure, axes = plt.subplots(
            1, 3, figsize=(14, 4)
        )

        datasets = [
            (cleaned, "Original"),
            (normalized, "Normalized"),
            (standardized, "Standardized")
        ]

        for ax, (data, title) in zip(
            axes, datasets
        ):
            sns.histplot(
                data[column],
                bins=8,
                ax=ax
            )

            ax.set_title(title)

        figure.suptitle(
            f"{column}: Scaling Comparison"
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR
            / f"{column.lower()}_scaling.png",
            dpi=200
        )

        plt.close(figure)


# Correlation heatmap

def plot_correlation(dataframe):
    plt.figure(figsize=(7, 6))

    correlation = dataframe[
        NUMERICAL_COLUMNS
    ].corr()

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    plt.title("Numerical Feature Correlation")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "correlation_heatmap.png",
        dpi=200
    )

    plt.close()


# Verify preprocessing results

def verify_results(
    cleaned,
    normalized,
    standardized,
    final_data
):
    heading("PREPROCESSING VERIFICATION")

    assert cleaned.isna().sum().sum() == 0

    assert cleaned.duplicated().sum() == 0

    assert np.isfinite(
        cleaned[NUMERICAL_COLUMNS]
    ).all().all()

    normalized_values = normalized[
        NUMERICAL_COLUMNS
    ].to_numpy()

    assert np.all(
        normalized_values >= -1e-9
    )

    assert np.all(
        normalized_values <= 1 + 1e-9
    )

    assert np.allclose(
        standardized[NUMERICAL_COLUMNS].mean(),
        0,
        atol=1e-8
    )

    assert final_data.isna().sum().sum() == 0

    assert len(final_data) == len(cleaned)

    print("All 8 built-in assertions passed.")


# Main program

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    heading("DATA PREPROCESSING TECHNIQUES")

    sns.set_theme(style="whitegrid")

    original = load_dataset()

    inspect_dataset(original)

    cleaned = remove_duplicates(original)

    cleaned = clean_text(cleaned)

    imputed = handle_missing_values(cleaned)

    cleaned = treat_outliers(imputed)

    cleaned.to_csv(
        OUTPUT_DIR / "cleaned_data.csv",
        index=False
    )

    normalized = normalize_data(cleaned)

    standardized = standardize_data(cleaned)

    label_encode_data(cleaned)

    one_hot_encode_data(cleaned)

    discretized = discretize_marks(cleaned)

    final_data = create_final_dataset(
        cleaned,
        normalized,
        discretized
    )

    plot_missing_values(original, cleaned)

    plot_outliers(imputed, cleaned)

    plot_scaling(
        cleaned,
        normalized,
        standardized
    )

    plot_correlation(cleaned)

    verify_results(
        cleaned,
        normalized,
        standardized,
        final_data
    )

    summary = pd.DataFrame([
        {
            "metric": "Total Records",
            "before": len(original),
            "after": len(cleaned)
        },
        {
            "metric": "Missing Values",
            "before": original.isna().sum().sum(),
            "after": cleaned.isna().sum().sum()
        },
        {
            "metric": "Duplicate Records",
            "before": original.duplicated().sum(),
            "after": cleaned.duplicated().sum()
        }
    ])

    summary.to_csv(
        OUTPUT_DIR / "preprocessing_summary.csv",
        index=False
    )

    heading("EXPERIMENT SUMMARY")

    print(summary.to_string(index=False))

    print("\nFinal Dataset Shape:", final_data.shape)

    print("\nData preprocessing completed.")

    print("Output files saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
