"""
Experiment 7A: K-Means Clustering

Features:
- Iris dataset
- Feature standardization
- K-Means++ initialization
- Elbow method
- Silhouette analysis
- PCA visualization
- Cluster centroids
- External evaluation
- CSV reports
"""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    adjusted_rand_score,
    normalized_mutual_info_score
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs" / "kmeans"

RANDOM_STATE = 42
N_CLUSTERS = 3


def heading(title):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# Load dataset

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

    dataframe["species"] = [
        class_names[label]
        for label in y
    ]

    print("Dataset Shape:", X.shape)
    print("Total Observations:", len(X))
    print("Number of Features:", X.shape[1])

    print("\nFirst Five Records:")
    print(dataframe.head())

    print("\nMissing Values:")
    print(dataframe.isnull().sum())

    dataframe.to_csv(
        OUTPUT_DIR / "iris_dataset.csv",
        index=False
    )

    return X, y, feature_names, dataframe


# Standardize numerical features

def standardize_data(X):

    heading("FEATURE STANDARDIZATION")

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    print(
        "Feature Means:",
        np.round(X_scaled.mean(axis=0), 6)
    )

    print(
        "Feature Standard Deviations:",
        np.round(X_scaled.std(axis=0), 6)
    )

    return X_scaled, scaler


# Demonstrate Euclidean distance

def demonstrate_distance():

    heading("EUCLIDEAN DISTANCE")

    point_a = np.array([2, 3])
    point_b = np.array([5, 7])

    distance = np.linalg.norm(
        point_a - point_b
    )

    print("Point A:", point_a)
    print("Point B:", point_b)
    print("Euclidean Distance:", distance)

    assert np.isclose(distance, 5.0)


# Train K-Means model

def train_kmeans(X_scaled, n_clusters):

    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=20,
        max_iter=300,
        random_state=RANDOM_STATE
    )

    model.fit(X_scaled)

    return model


# Analyze different cluster counts

def analyze_cluster_counts(X_scaled):

    heading("ELBOW AND SILHOUETTE ANALYSIS")

    records = []

    for k in range(1, 9):

        model = train_kmeans(
            X_scaled,
            k
        )

        labels = model.labels_

        silhouette = (
            silhouette_score(
                X_scaled,
                labels
            )
            if k > 1
            else np.nan
        )

        records.append({
            "clusters": k,
            "inertia": model.inertia_,
            "silhouette_score": silhouette,
            "iterations": model.n_iter_
        })

    comparison = pd.DataFrame(records)

    print(
        comparison.round(6).to_string(index=False)
    )

    comparison.to_csv(
        OUTPUT_DIR / "cluster_count_analysis.csv",
        index=False
    )

    valid_scores = comparison.dropna(
        subset=["silhouette_score"]
    )

    best_row = valid_scores.loc[
        valid_scores["silhouette_score"].idxmax()
    ]

    print(
        "\nHighest Silhouette Score at K =",
        int(best_row["clusters"])
    )

    # Elbow method visualization

    plt.figure(figsize=(9, 6))

    plt.plot(
        comparison["clusters"],
        comparison["inertia"],
        marker="o"
    )

    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.title("K-Means Elbow Method")
    plt.xticks(range(1, 9))
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "elbow_method.png",
        dpi=200
    )

    plt.close()

    # Silhouette comparison

    plt.figure(figsize=(9, 6))

    plt.plot(
        valid_scores["clusters"],
        valid_scores["silhouette_score"],
        marker="s"
    )

    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    plt.title("Silhouette Score Analysis")
    plt.xticks(range(2, 9))
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "silhouette_analysis.png",
        dpi=200
    )

    plt.close()


# Evaluate clustering performance

def evaluate_clustering(
    X_scaled,
    y,
    model
):

    heading("K-MEANS EVALUATION")

    labels = model.labels_

    silhouette = silhouette_score(
        X_scaled,
        labels
    )

    ari = adjusted_rand_score(
        y,
        labels
    )

    nmi = normalized_mutual_info_score(
        y,
        labels
    )

    result = {
        "algorithm": "K-Means",
        "clusters": model.n_clusters,
        "inertia": model.inertia_,
        "iterations": model.n_iter_,
        "silhouette_score": silhouette,
        "adjusted_rand_index": ari,
        "normalized_mutual_information": nmi
    }

    for key, value in result.items():

        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.6f}")

        else:
            print(f"{key}: {value}")

    print("\nCluster Sizes:")

    counts = np.bincount(
        labels,
        minlength=model.n_clusters
    )

    for cluster_id, count in enumerate(counts):

        print(
            f"Cluster {cluster_id}: "
            f"{count} observations"
        )

    pd.DataFrame([result]).to_csv(
        OUTPUT_DIR / "evaluation_metrics.csv",
        index=False
    )

    pd.DataFrame({
        "cluster": np.arange(model.n_clusters),
        "observations": counts
    }).to_csv(
        OUTPUT_DIR / "cluster_sizes.csv",
        index=False
    )

    return result


# Display and export cluster centroids

def export_centroids(
    model,
    scaler,
    feature_names
):

    heading("CLUSTER CENTROIDS")

    standardized_centroids = (
        model.cluster_centers_
    )

    original_centroids = (
        scaler.inverse_transform(
            standardized_centroids
        )
    )

    standardized_df = pd.DataFrame(
        standardized_centroids,
        columns=feature_names
    )

    original_df = pd.DataFrame(
        original_centroids,
        columns=feature_names
    )

    standardized_df.index.name = "cluster"
    original_df.index.name = "cluster"

    print("\nStandardized Centroids:")

    print(
        standardized_df.round(4)
    )

    print("\nCentroids in Original Units:")

    print(
        original_df.round(4)
    )

    standardized_df.to_csv(
        OUTPUT_DIR / "standardized_centroids.csv"
    )

    original_df.to_csv(
        OUTPUT_DIR / "original_centroids.csv"
    )


# PCA visualization

def visualize_clusters(
    X_scaled,
    model
):

    heading("PCA CLUSTER VISUALIZATION")

    pca = PCA(n_components=2)

    X_pca = pca.fit_transform(
        X_scaled
    )

    centroid_pca = pca.transform(
        model.cluster_centers_
    )

    print(
        "Explained Variance Ratio:",
        pca.explained_variance_ratio_
    )

    labels = model.labels_

    plt.figure(figsize=(10, 7))

    for cluster_id in range(
        model.n_clusters
    ):

        mask = labels == cluster_id

        plt.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            label=f"Cluster {cluster_id}",
            alpha=0.75
        )

    plt.scatter(
        centroid_pca[:, 0],
        centroid_pca[:, 1],
        marker="X",
        s=250,
        c="black",
        label="Centroids"
    )

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title("K-Means Clustering - PCA")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "kmeans_clusters.png",
        dpi=200
    )

    plt.close()

    return X_pca


# Visualize silhouette coefficients

def visualize_silhouette(
    X_scaled,
    labels
):

    values = silhouette_samples(
        X_scaled,
        labels
    )

    average = silhouette_score(
        X_scaled,
        labels
    )

    plt.figure(figsize=(9, 7))

    lower = 10

    for cluster_id in np.unique(labels):

        cluster_values = np.sort(
            values[labels == cluster_id]
        )

        upper = lower + len(cluster_values)

        plt.fill_betweenx(
            np.arange(lower, upper),
            0,
            cluster_values,
            alpha=0.75
        )

        plt.text(
            -0.08,
            lower + len(cluster_values) / 2,
            str(cluster_id)
        )

        lower = upper + 10

    plt.axvline(
        average,
        linestyle="--",
        color="red",
        label=f"Mean = {average:.4f}"
    )

    plt.xlabel("Silhouette Coefficient")
    plt.ylabel("Cluster")
    plt.title("K-Means Silhouette Plot")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "silhouette_plot.png",
        dpi=200
    )

    plt.close()


# Export observation assignments

def export_assignments(
    dataframe,
    X_scaled,
    X_pca,
    model
):

    result = dataframe.copy()

    result["cluster"] = model.labels_

    result["pca_component_1"] = X_pca[:, 0]
    result["pca_component_2"] = X_pca[:, 1]

    result["silhouette_coefficient"] = (
        silhouette_samples(
            X_scaled,
            model.labels_
        )
    )

    result.to_csv(
        OUTPUT_DIR / "cluster_assignments.csv",
        index=False
    )

    contingency = pd.crosstab(
        result["species"],
        result["cluster"]
    )

    print("\nSpecies vs Cluster Assignments:")

    print(contingency)

    contingency.to_csv(
        OUTPUT_DIR / "species_cluster_table.csv"
    )

    plt.figure(figsize=(8, 5))

    sns.heatmap(
        contingency,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title("Species vs K-Means Clusters")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "species_cluster_heatmap.png",
        dpi=200
    )

    plt.close()


# Verify clustering properties

def verify_results(
    X_scaled,
    model
):

    heading("RESULT VERIFICATION")

    labels = model.labels_

    assert X_scaled.shape == (150, 4)

    assert len(labels) == 150

    assert len(np.unique(labels)) == N_CLUSTERS

    assert np.isfinite(
        model.cluster_centers_
    ).all()

    assert np.allclose(
        X_scaled.mean(axis=0),
        0,
        atol=1e-8
    )

    assert np.allclose(
        X_scaled.std(axis=0),
        1
    )

    assigned_centroids = (
        model.cluster_centers_[labels]
    )

    calculated_inertia = np.sum(
        (X_scaled - assigned_centroids) ** 2
    )

    assert np.isclose(
        calculated_inertia,
        model.inertia_
    )

    assert -1 <= silhouette_score(
        X_scaled,
        labels
    ) <= 1

    print("All 8 built-in assertions passed.")


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sns.set_theme(style="whitegrid")

    heading("K-MEANS CLUSTERING")

    demonstrate_distance()

    X, y, feature_names, dataframe = (
        load_dataset()
    )

    X_scaled, scaler = standardize_data(X)

    analyze_cluster_counts(X_scaled)

    # Three clusters are selected for
    # comparison with the known species.

    model = train_kmeans(
        X_scaled,
        N_CLUSTERS
    )

    evaluate_clustering(
        X_scaled,
        y,
        model
    )

    export_centroids(
        model,
        scaler,
        feature_names
    )

    X_pca = visualize_clusters(
        X_scaled,
        model
    )

    visualize_silhouette(
        X_scaled,
        model.labels_
    )

    export_assignments(
        dataframe,
        X_scaled,
        X_pca,
        model
    )

    verify_results(
        X_scaled,
        model
    )

    heading("EXPERIMENT COMPLETED")

    print("Output Directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
