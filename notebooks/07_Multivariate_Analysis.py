
# ============================================================
# CUSTOMER CHURN PREDICTION
# STEP 07: MULTIVARIATE ANALYSIS
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from mpl_toolkits.mplot3d import Axes3D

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
    "multivariate_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("\nDATASET LOADED SUCCESSFULLY")
print("=" * 60)

print("Shape:", df.shape)
print(df.head())

# ------------------------------------------------------------
# 3. FEATURE SELECTION
# ------------------------------------------------------------

numeric_cols = df.select_dtypes(
    include=np.number
).columns.tolist()

categorical_cols = df.select_dtypes(
    include="object"
).columns.tolist()

print("\nNumeric Columns:")
print(numeric_cols)

print("\nCategorical Columns:")
print(categorical_cols)

# ------------------------------------------------------------
# 4. PAIR PLOT
# ------------------------------------------------------------

pair_cols = [
    col for col in
    ["tenure", "MonthlyCharges", "TotalCharges"]
    if col in df.columns
]

if len(pair_cols) >= 2:

    pair_data = df[pair_cols + ["Churn"]].copy()

    if len(pair_data) > 2000:
        pair_data = pair_data.sample(
            n=2000,
            random_state=42
        )

    sns.pairplot(
        pair_data,
        vars=pair_cols,
        hue="Churn",
        diag_kind="hist"
    )

    plt.suptitle(
        "Multivariate Pair Plot",
        y=1.02
    )

    plt.savefig(
        os.path.join(OUTPUT_DIR, "pair_plot.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

# ------------------------------------------------------------
# 5. CORRELATION HEATMAP
# ------------------------------------------------------------

correlation = df[numeric_cols].corr()

plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Multivariate Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "correlation_heatmap.png"),
    dpi=300
)

plt.show()
plt.close()

# ------------------------------------------------------------
# 6. 3D SCATTER PLOT
# ------------------------------------------------------------

fig = plt.figure(figsize=(10, 8))

ax = fig.add_subplot(111, projection="3d")

colors = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

scatter = ax.scatter(
    df["tenure"],
    df["MonthlyCharges"],
    df["TotalCharges"],
    c=colors,
    cmap="coolwarm",
    alpha=0.6
)

ax.set_xlabel("Tenure")
ax.set_ylabel("Monthly Charges")
ax.set_zlabel("Total Charges")

ax.set_title(
    "3D Customer Churn Analysis"
)

plt.colorbar(
    scatter,
    label="Churn (No=0, Yes=1)"
)

plt.savefig(
    os.path.join(OUTPUT_DIR, "3d_scatter_plot.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ------------------------------------------------------------
# 7. BUBBLE CHART
# ------------------------------------------------------------

plt.figure(figsize=(12, 7))

sns.scatterplot(
    data=df,
    x="tenure",
    y="MonthlyCharges",
    size="TotalCharges",
    hue="Churn",
    sizes=(20, 400),
    alpha=0.6
)

plt.title(
    "Bubble Chart: Tenure vs Monthly Charges"
)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "bubble_chart.png"),
    dpi=300
)

plt.show()
plt.close()

# ------------------------------------------------------------
# 8. MULTIVARIATE GROUP ANALYSIS
# ------------------------------------------------------------

group_analysis = df.groupby(
    ["Contract", "Churn"]
).agg(
    Customer_Count=("Churn", "count"),
    Average_Tenure=("tenure", "mean"),
    Average_MonthlyCharges=("MonthlyCharges", "mean"),
    Average_TotalCharges=("TotalCharges", "mean")
).round(2)

print("\nCONTRACT AND CHURN GROUP ANALYSIS")
print("=" * 60)

print(group_analysis)

group_analysis.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "contract_churn_group_analysis.csv"
    )
)

# ------------------------------------------------------------
# 9. PIVOT TABLE ANALYSIS
# ------------------------------------------------------------

pivot_table = pd.pivot_table(
    df,
    index="Contract",
    columns="Churn",
    values="MonthlyCharges",
    aggfunc="mean"
)

print("\nPIVOT TABLE: CONTRACT VS CHURN")
print("=" * 60)

print(pivot_table.round(2))

pivot_table.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "contract_churn_pivot_table.csv"
    )
)

# ------------------------------------------------------------
# 10. MULTIVARIATE CHURN RATE
# ------------------------------------------------------------

churn_pivot = pd.pivot_table(
    df,
    index="Contract",
    columns="InternetService",
    values="Churn",
    aggfunc=lambda x: (x == "Yes").mean() * 100
)

print("\nCHURN RATE: CONTRACT VS INTERNET SERVICE")
print("=" * 60)

print(churn_pivot.round(2))

plt.figure(figsize=(12, 7))

sns.heatmap(
    churn_pivot,
    annot=True,
    cmap="YlOrRd",
    fmt=".2f"
)

plt.title(
    "Churn Rate: Contract vs Internet Service (%)"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "contract_internet_churn_heatmap.png"
    ),
    dpi=300
)

plt.show()
plt.close()

# ------------------------------------------------------------
# 11. SAVE FINAL ANALYSIS REPORT
# ------------------------------------------------------------

report_path = os.path.join(
    OUTPUT_DIR,
    "multivariate_analysis_report.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("CUSTOMER CHURN MULTIVARIATE ANALYSIS\n")
    file.write("=" * 60 + "\n\n")

    file.write(f"Dataset Shape: {df.shape}\n\n")

    file.write("Contract and Churn Group Analysis:\n")
    file.write(group_analysis.to_string())

    file.write("\n\nContract vs Churn Pivot Table:\n")
    file.write(pivot_table.round(2).to_string())

    file.write("\n\nContract vs Internet Service Churn Rate:\n")
    file.write(churn_pivot.round(2).to_string())

print("\nMULTIVARIATE ANALYSIS COMPLETED!")
print("Output Folder:", OUTPUT_DIR)
print("Report Saved:", report_path)