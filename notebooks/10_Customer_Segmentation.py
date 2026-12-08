
# ============================================================
# CUSTOMER CHURN PREDICTION
# STEP 10: CUSTOMER SEGMENTATION
# K-MEANS CLUSTERING
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ------------------------------------------------------------
# 1. PATH SETUP
# ------------------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "customer_churn_cleaned.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "visualizations",
    "customer_segmentation"
)

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("\nDATASET LOADED SUCCESSFULLY")
print("=" * 60)

print("Dataset Shape:", df.shape)

# ------------------------------------------------------------
# 3. FEATURE SELECTION
# ------------------------------------------------------------

features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

X = df[features].copy()

print("\nSELECTED FEATURES")
print("=" * 60)

print(X.head())

# ------------------------------------------------------------
# 4. FEATURE SCALING
# ------------------------------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nFEATURE SCALING COMPLETED")

# ------------------------------------------------------------
# 5. ELBOW METHOD
# ------------------------------------------------------------

print("\nELBOW METHOD")
print("=" * 60)

inertia_values = []

k_values = range(2, 11)

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    inertia_values.append(
        kmeans.inertia_
    )

    print(
        f"K = {k}, "
        f"Inertia = {kmeans.inertia_:.2f}"
    )

plt.figure(figsize=(9, 5))

plt.plot(
    list(k_values),
    inertia_values,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")

plt.title("Elbow Method")

plt.xticks(list(k_values))
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "elbow_method.png"
    ),
    dpi=300
)

plt.show()
plt.close()

# ------------------------------------------------------------
# 6. SILHOUETTE SCORE
# ------------------------------------------------------------

print("\nSILHOUETTE SCORE ANALYSIS")
print("=" * 60)

silhouette_results = []

for k in range(2, 7):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_scaled)

    score = silhouette_score(
        X_scaled,
        labels
    )

    silhouette_results.append({
        "K": k,
        "Silhouette_Score": score
    })

    print(
        f"K = {k}, "
        f"Silhouette Score = {score:.4f}"
    )

silhouette_df = pd.DataFrame(
    silhouette_results
)

silhouette_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "silhouette_scores.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 7. SELECT BEST K
# ------------------------------------------------------------

best_k = int(
    silhouette_df.loc[
        silhouette_df["Silhouette_Score"].idxmax(),
        "K"
    ]
)

print("\nBEST NUMBER OF CLUSTERS:", best_k)

# ------------------------------------------------------------
# 8. FINAL K-MEANS MODEL
# ------------------------------------------------------------

final_model = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["Cluster"] = final_model.fit_predict(
    X_scaled
)

print("\nCLUSTERING COMPLETED")
print("=" * 60)

print(df["Cluster"].value_counts().sort_index())

# ------------------------------------------------------------
# 9. CLUSTER PROFILE
# ------------------------------------------------------------

cluster_profile = df.groupby(
    "Cluster"
).agg(
    Customer_Count=("Cluster", "count"),
    Average_Tenure=("tenure", "mean"),
    Average_MonthlyCharges=("MonthlyCharges", "mean"),
    Average_TotalCharges=("TotalCharges", "mean")
).round(2)

print("\nCUSTOMER CLUSTER PROFILE")
print("=" * 60)

print(cluster_profile)

cluster_profile.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "cluster_profile.csv"
    )
)

# ------------------------------------------------------------
# 10. CHURN RATE BY CLUSTER
# ------------------------------------------------------------

churn_by_cluster = pd.crosstab(
    df["Cluster"],
    df["Churn"],
    normalize="index"
) * 100

print("\nCHURN DISTRIBUTION BY CLUSTER (%)")
print("=" * 60)

print(churn_by_cluster.round(2))

churn_by_cluster.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "churn_by_cluster.csv"
    )
)

# ------------------------------------------------------------
# 11. ELBOW AND SILHOUETTE VISUALIZATION
# ------------------------------------------------------------

plt.figure(figsize=(9, 5))

sns.barplot(
    data=silhouette_df,
    x="K",
    y="Silhouette_Score"
)

plt.title("Silhouette Score Comparison")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "silhouette_comparison.png"
    ),
    dpi=300
)

plt.show()
plt.close()

# ------------------------------------------------------------
# 12. CLUSTER VISUALIZATION
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="tenure",
    y="MonthlyCharges",
    hue="Cluster",
    palette="viridis",
    s=60
)

plt.title(
    "Customer Segmentation: Tenure vs Monthly Charges"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "customer_clusters.png"
    ),
    dpi=300
)

plt.show()
plt.close()

# ------------------------------------------------------------
# 13. 3D CLUSTER VISUALIZATION
# ------------------------------------------------------------

fig = plt.figure(figsize=(10, 8))

ax = fig.add_subplot(
    111,
    projection="3d"
)

scatter = ax.scatter(
    df["tenure"],
    df["MonthlyCharges"],
    df["TotalCharges"],
    c=df["Cluster"],
    cmap="viridis",
    alpha=0.6
)

ax.set_xlabel("Tenure")
ax.set_ylabel("Monthly Charges")
ax.set_zlabel("Total Charges")

ax.set_title("3D Customer Segmentation")

plt.colorbar(
    scatter,
    label="Cluster"
)

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "3d_customer_clusters.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ------------------------------------------------------------
# 14. CLUSTER-WISE CHURN RATE CHART
# ------------------------------------------------------------

if "Yes" in churn_by_cluster.columns:

    plt.figure(figsize=(9, 5))

    churn_rate = churn_by_cluster["Yes"]

    sns.barplot(
        x=churn_rate.index,
        y=churn_rate.values
    )

    plt.title("Churn Rate by Customer Cluster")
    plt.xlabel("Cluster")
    plt.ylabel("Churn Rate (%)")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "churn_rate_by_cluster.png"
        ),
        dpi=300
    )

    plt.show()
    plt.close()

# ------------------------------------------------------------
# 15. SAVE SEGMENTED DATASET
# ------------------------------------------------------------

SEGMENTED_DATA_PATH = os.path.join(
    PROCESSED_DIR,
    "customer_churn_segmented.csv"
)

df.to_csv(
    SEGMENTED_DATA_PATH,
    index=False
)

# ------------------------------------------------------------
# 16. SAVE FINAL REPORT
# ------------------------------------------------------------

report_path = os.path.join(
    OUTPUT_DIR,
    "customer_segmentation_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("CUSTOMER SEGMENTATION REPORT\n")
    file.write("=" * 60 + "\n\n")

    file.write(f"Dataset Shape: {df.shape}\n")
    file.write(f"Best Number of Clusters: {best_k}\n\n")

    file.write("CLUSTER PROFILE\n")
    file.write(cluster_profile.to_string())

    file.write("\n\nCHURN DISTRIBUTION BY CLUSTER\n")
    file.write(churn_by_cluster.round(2).to_string())

    file.write("\n\nSILHOUETTE SCORES\n")
    file.write(silhouette_df.to_string(index=False))

print("\n" + "=" * 60)
print("CUSTOMER SEGMENTATION COMPLETED!")
print("Best K:", best_k)
print("Output Folder:", OUTPUT_DIR)
print("Segmented Dataset:", SEGMENTED_DATA_PATH)
print("Report:", report_path)
print("=" * 60)
