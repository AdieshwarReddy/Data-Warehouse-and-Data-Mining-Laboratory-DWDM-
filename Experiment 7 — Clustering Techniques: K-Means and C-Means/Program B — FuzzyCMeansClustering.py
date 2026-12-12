"""
Experiment 7B: Fuzzy C-Means Clustering

Features:
- Iris dataset
- Feature standardization
- Fuzzy membership matrix
- Membership-weighted centroids
- Fuzzy Partition Coefficient
- Objective function convergence
- PCA visualization
- Silhouette score
- External clustering evaluation
"""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

import skfuzzy as fuzz

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs" / "fuzzy_cmeans"

RANDOM_STATE = 42
N_CLUSTERS = 3
FUZZINESS = 2.0
ERROR = 1e-5
MAX_ITERATIONS = 1000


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

    dataframe.to_csv(
        OUTPUT_DIR / "iris_dataset.csv",
        index=False
    )

    return X, y, feature_names, dataframe


# Standardize dataset

def standardize_data(X):

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled, scaler


# Demonstrate fuzzy membership

def demonstrate_membership():

    heading("FUZZY MEMBERSHIP EXAMPLE")

    membership = np.array([
        [0.80, 0.15, 0.05],
        [0.20, 0.70, 0.10],
        [0.35, 0.30, 0.35]
    ])

    dataframe = pd.DataFrame(
        membership,
        columns=[
            "cluster_0",
            "cluster_1",
            "cluster_2"
        ]
    )

    dataframe["membership_sum"] = (
        membership.sum(axis=1)
    )

    dataframe["maximum_membership"] = (
        membership.max(axis=1)
    )

    print(dataframe)

    assert np.allclose(
        membership.sum(axis=1),
        1.0
    )

    dataframe.to_csv(
        OUTPUT_DIR / "membership_example.csv",
        index=False
    )


# Train Fuzzy C-Means

def train_fuzzy_cmeans(
    X_scaled,
    n_clusters=N_CLUSTERS,
    fuzziness=FUZZINESS
):

    (
        centroids,
        membership,
        initial_membership,
        distances,
        objective_history,
        iterations,
        fpc
    ) = fuzz.cluster.cmeans(
        data=X_scaled.T,
        c=n_clusters,
        m=fuzziness,
        error=ERROR,
        maxiter=MAX_ITERATIONS,
        init=None,
        seed=RANDOM_STATE
    )

    # Scikit-fuzzy returns membership
    # in clusters x observations format.

    membership = membership.T

    labels = np.argmax(
        membership,
        axis=1
    )

    return {
        "centroids": centroids,
        "membership": membership,
        "labels": labels,
        "objective_history": objective_history,
        "iterations": iterations,
        "fpc": fpc,
        "clusters": n_clusters,
        "fuzziness": fuzziness
    }


# Evaluate clustering

def evaluate_clustering(
    X_scaled,
    y,
    result
):

    heading("FUZZY C-MEANS EVALUATION")

    labels = result["labels"]

    unique_labels = np.unique(labels)

    silhouette = (
        silhouette_score(
            X_scaled,
            labels
        )
        if 1 < len(unique_labels) < len(labels)
        else np.nan
    )

    ari = adjusted_rand_score(
        y,
        labels
    )

    nmi = normalized_mutual_info_score(
        y,
        labels
    )

    metrics = {
        "algorithm": "Fuzzy C-Means",
        "clusters": result["clusters"],
        "fuzziness": result["fuzziness"],
        "iterations": result["iterations"],
        "final_objective": (
            result["objective_history"][-1]
        ),
        "fuzzy_partition_coefficient": (
            result["fpc"]
        ),
        "silhouette_score": silhouette,
        "adjusted_rand_index": ari,
        "normalized_mutual_information": nmi
    }

    for key, value in metrics.items():

        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.6f}")

        else:
            print(f"{key}: {value}")

    counts = np.bincount(
        labels,
        minlength=result["clusters"]
    )

    print("\nMaximum-Membership Cluster Sizes:")

    for cluster_id, count in enumerate(counts):

        print(
            f"Cluster {cluster_id}: "
            f"{count} observations"
        )

    pd.DataFrame([metrics]).to_csv(
        OUTPUT_DIR / "evaluation_metrics.csv",
        index=False
    )

    pd.DataFrame({
        "cluster": np.arange(result["clusters"]),
        "observations": counts
    }).to_csv(
        OUTPUT_DIR / "cluster_sizes.csv",
        index=False
    )

    return metrics


# Export centroids

def export_centroids(
    result,
    scaler,
    feature_names
):

    heading("FUZZY CLUSTER CENTROIDS")

    standardized_centroids = (
        result["centroids"]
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


# Export fuzzy membership matrix

def export_membership(
    dataframe,
    result
):

    heading("FUZZY MEMBERSHIP MATRIX")

    membership = result["membership"]

    membership_df = pd.DataFrame(
        membership,
        columns=[
            f"membership_cluster_{i}"
            for i in range(result["clusters"])
        ]
    )

    membership_df["membership_sum"] = (
        membership.sum(axis=1)
    )

    membership_df["maximum_membership"] = (
        membership.max(axis=1)
    )

    membership_df["assigned_cluster"] = (
        result["labels"]
    )

    print("\nFirst Ten Membership Records:")

    print(
        membership_df.head(10).round(6)
    )

    membership_df.to_csv(
        OUTPUT_DIR / "membership_matrix.csv",
        index=False
    )

    assignments = pd.concat(
        [
            dataframe.reset_index(drop=True),
            membership_df
        ],
        axis=1
    )

    assignments.to_csv(
        OUTPUT_DIR / "cluster_assignments.csv",
        index=False
    )

    ambiguous = assignments.sort_values(
        "maximum_membership"
    ).head(10)

    ambiguous.to_csv(
        OUTPUT_DIR / "ambiguous_observations.csv",
        index=False
    )

    print("\nMost Ambiguous Observations:")

    print(
        ambiguous[
            [
                "species",
                "maximum_membership",
                "assigned_cluster"
            ]
        ].round(6)
    )

    return assignments


# PCA visualization

def visualize_clusters(
    X_scaled,
    result
):

    pca = PCA(n_components=2)

    X_pca = pca.fit_transform(
        X_scaled
    )

    centroids_pca = pca.transform(
        result["centroids"]
    )

    labels = result["labels"]

    maximum_membership = (
        result["membership"].max(axis=1)
    )

    plt.figure(figsize=(10, 7))

    for cluster_id in range(
        result["clusters"]
    ):

        mask = labels == cluster_id

        plt.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=30 + 70 * maximum_membership[mask],
            alpha=0.75,
            label=f"Cluster {cluster_id}"
        )

    plt.scatter(
        centroids_pca[:, 0],
        centroids_pca[:, 1],
        marker="X",
        s=250,
        c="black",
        label="Fuzzy Centroids"
    )

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title("Fuzzy C-Means Clustering - PCA")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "fuzzy_clusters.png",
        dpi=200
    )

    plt.close()

    # Maximum membership visualization

    plt.figure(figsize=(10, 7))

    scatter = plt.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=maximum_membership,
        cmap="viridis",
        s=65,
        vmin=1 / result["clusters"],
        vmax=1
    )

    plt.colorbar(
        scatter,
        label="Maximum Membership"
    )

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title("Fuzzy Membership Strength")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "membership_strength.png",
        dpi=200
    )

    plt.close()


# Visualize membership matrix

def visualize_membership(result):

    membership = result["membership"]

    plt.figure(figsize=(9, 10))

    sns.heatmap(
        membership,
        cmap="viridis",
        vmin=0,
        vmax=1,
        xticklabels=[
            f"Cluster {i}"
            for i in range(result["clusters"])
        ],
        yticklabels=10
    )

    plt.xlabel("Cluster")
    plt.ylabel("Observation")
    plt.title("Fuzzy Membership Matrix")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "membership_heatmap.png",
        dpi=200
    )

    plt.close()


# Plot objective function convergence

def visualize_convergence(result):

    history = result["objective_history"]

    iterations = np.arange(
        1,
        len(history) + 1
    )

    dataframe = pd.DataFrame({
        "iteration": iterations,
        "objective": history
    })

    dataframe.to_csv(
        OUTPUT_DIR / "objective_history.csv",
        index=False
    )

    plt.figure(figsize=(9, 6))

    plt.plot(
        iterations,
        history,
        marker="o",
        markersize=3
    )

    plt.xlabel("Iteration")
    plt.ylabel("Objective Function")
    plt.title("Fuzzy C-Means Convergence")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "objective_convergence.png",
        dpi=200
    )

    plt.close()


# Analyze different cluster counts

def analyze_cluster_counts(X_scaled):

    heading("FUZZY CLUSTER COUNT ANALYSIS")

    records = []

    for k in range(2, 9):

        result = train_fuzzy_cmeans(
            X_scaled,
            n_clusters=k
        )

        labels = result["labels"]

        unique_labels = np.unique(labels)

        silhouette = (
            silhouette_score(
                X_scaled,
                labels
            )
            if 1 < len(unique_labels) < len(labels)
            else np.nan
        )

        records.append({
            "clusters": k,
            "fpc": result["fpc"],
            "silhouette_score": silhouette,
            "iterations": result["iterations"],
            "final_objective": (
                result["objective_history"][-1]
            )
        })

    comparison = pd.DataFrame(records)

    print(
        comparison.round(6).to_string(index=False)
    )

    comparison.to_csv(
        OUTPUT_DIR / "cluster_count_analysis.csv",
        index=False
    )

    plt.figure(figsize=(9, 6))

    plt.plot(
        comparison["clusters"],
        comparison["fpc"],
        marker="o",
        label="FPC"
    )

    plt.plot(
        comparison["clusters"],
        comparison["silhouette_score"],
        marker="s",
        label="Silhouette Score"
    )

    plt.xlabel("Number of Clusters")
    plt.ylabel("Evaluation Score")
    plt.title("Fuzzy Cluster Count Analysis")
    plt.xticks(range(2, 9))
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "cluster_count_analysis.png",
        dpi=200
    )

    plt.close()


# Analyze the fuzziness parameter

def analyze_fuzziness(X_scaled):

    heading("FUZZINESS PARAMETER ANALYSIS")

    records = []

    for m in [1.5, 2.0, 2.5, 3.0]:

        result = train_fuzzy_cmeans(
            X_scaled,
            fuzziness=m
        )

        records.append({
            "fuzziness": m,
            "fpc": result["fpc"],
            "mean_maximum_membership": (
                result["membership"]
                .max(axis=1)
                .mean()
            ),
            "iterations": result["iterations"]
        })

    comparison = pd.DataFrame(records)

    print(
        comparison.round(6).to_string(index=False)
    )

    comparison.to_csv(
        OUTPUT_DIR / "fuzziness_analysis.csv",
        index=False
    )

    plt.figure(figsize=(9, 6))

    plt.plot(
        comparison["fuzziness"],
        comparison["fpc"],
        marker="o",
        label="FPC"
    )

    plt.plot(
        comparison["fuzziness"],
        comparison["mean_maximum_membership"],
        marker="s",
        label="Mean Maximum Membership"
    )

    plt.xlabel("Fuzziness Parameter")
    plt.ylabel("Membership Score")
    plt.title("Effect of Fuzziness Parameter")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "fuzziness_analysis.png",
        dpi=200
    )

    plt.close()


# Compare clusters with known species

def visualize_species_clusters(assignments):

    contingency = pd.crosstab(
        assignments["species"],
        assignments["assigned_cluster"]
    )

    print("\nSpecies vs Fuzzy Clusters:")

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

    plt.title("Species vs Fuzzy C-Means Clusters")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "species_cluster_heatmap.png",
        dpi=200
    )

    plt.close()


# Verify fuzzy clustering properties

def verify_results(
    X_scaled,
    result
):

    heading("RESULT VERIFICATION")

    membership = result["membership"]

    centroids = result["centroids"]

    labels = result["labels"]

    k = result["clusters"]

    assert membership.shape == (
        len(X_scaled),
        k
    )

    assert centroids.shape == (
        k,
        X_scaled.shape[1]
    )

    assert np.isfinite(membership).all()

    assert np.all(membership >= 0)

    assert np.all(membership <= 1 + 1e-10)

    assert np.allclose(
        membership.sum(axis=1),
        1.0
    )

    assert len(labels) == len(X_scaled)

    calculated_fpc = (
        np.sum(membership ** 2)
        / len(X_scaled)
    )

    assert np.isclose(
        calculated_fpc,
        result["fpc"]
    )

    assert (
        1 / k - 1e-10
        <= result["fpc"]
        <= 1 + 1e-10
    )

    assert np.isfinite(
        result["objective_history"]
    ).all()

    print("All 10 built-in assertions passed.")


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sns.set_theme(style="whitegrid")

    heading("FUZZY C-MEANS CLUSTERING")

    demonstrate_membership()

    X, y, feature_names, dataframe = (
        load_dataset()
    )

    X_scaled, scaler = standardize_data(X)

    result = train_fuzzy_cmeans(
        X_scaled
    )

    evaluate_clustering(
        X_scaled,
        y,
        result
    )

    export_centroids(
        result,
        scaler,
        feature_names
    )

    assignments = export_membership(
        dataframe,
        result
    )

    visualize_clusters(
        X_scaled,
        result
    )

    visualize_membership(result)

    visualize_convergence(result)

    visualize_species_clusters(
        assignments
    )

    analyze_cluster_counts(X_scaled)

    analyze_fuzziness(X_scaled)

    verify_results(
        X_scaled,
        result
    )

    heading("EXPERIMENT COMPLETED")

    print("Output Directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
