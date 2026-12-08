
# ============================================================
# CUSTOMER CHURN PREDICTION
# STEP 09: OUTLIER DETECTION
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import zscore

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
    "outlier_detection"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("\nDATASET LOADED SUCCESSFULLY")
print("=" * 60)

print("Dataset Shape:", df.shape)

# ------------------------------------------------------------
# 3. SELECT NUMERICAL FEATURES
# ------------------------------------------------------------

numeric_cols = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

print("\nNumerical Features:")
print(numeric_cols)

# ------------------------------------------------------------
# 4. DESCRIPTIVE STATISTICS
# ------------------------------------------------------------

print("\nDESCRIPTIVE STATISTICS")
print("=" * 60)

print(df[numeric_cols].describe())

# ------------------------------------------------------------
# 5. IQR METHOD
# ------------------------------------------------------------

print("\nIQR OUTLIER DETECTION")
print("=" * 60)

iqr_results = []

for col in numeric_cols:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - (1.5 * IQR)
    upper_bound = Q3 + (1.5 * IQR)

    outliers = df[
        (df[col] < lower_bound) |
        (df[col] > upper_bound)
    ]

    outlier_count = len(outliers)

    outlier_percentage = (
        outlier_count / len(df)
    ) * 100

    iqr_results.append({
        "Feature": col,
        "Q1": Q1,
        "Q3": Q3,
        "IQR": IQR,
        "Lower_Bound": lower_bound,
        "Upper_Bound": upper_bound,
        "Outlier_Count": outlier_count,
        "Outlier_Percentage": outlier_percentage
    })

    print(f"\nFeature: {col}")
    print("Q1:", Q1)
    print("Q3:", Q3)
    print("IQR:", IQR)
    print("Lower Bound:", lower_bound)
    print("Upper Bound:", upper_bound)
    print("Outlier Count:", outlier_count)
    print(
        "Outlier Percentage:",
        round(outlier_percentage, 2), "%"
    )

iqr_df = pd.DataFrame(iqr_results)

iqr_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "iqr_outlier_summary.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 6. Z-SCORE METHOD
# ------------------------------------------------------------

print("\nZ-SCORE OUTLIER DETECTION")
print("=" * 60)

zscore_results = []

for col in numeric_cols:

    z_scores = zscore(df[col])

    outlier_mask = np.abs(z_scores) > 3

    outlier_count = outlier_mask.sum()

    outlier_percentage = (
        outlier_count / len(df)
    ) * 100

    zscore_results.append({
        "Feature": col,
        "Outlier_Count": outlier_count,
        "Outlier_Percentage": outlier_percentage
    })

    print(f"\nFeature: {col}")
    print("Outlier Count:", outlier_count)
    print(
        "Outlier Percentage:",
        round(outlier_percentage, 2), "%"
    )

zscore_df = pd.DataFrame(zscore_results)

zscore_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "zscore_outlier_summary.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 7. BOXPLOT FOR ALL NUMERICAL FEATURES
# ------------------------------------------------------------

for col in numeric_cols:

    plt.figure(figsize=(9, 5))

    sns.boxplot(
        x=df[col]
    )

    plt.title(f"Outlier Detection - {col}")
    plt.xlabel(col)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"{col}_boxplot.png"
        ),
        dpi=300
    )

    plt.show()
    plt.close()

# ------------------------------------------------------------
# 8. HISTOGRAM WITH DISTRIBUTION
# ------------------------------------------------------------

for col in numeric_cols:

    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=df,
        x=col,
        kde=True
    )

    plt.title(f"Distribution of {col}")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"{col}_distribution.png"
        ),
        dpi=300
    )

    plt.show()
    plt.close()

# ------------------------------------------------------------
# 9. OUTLIER ANALYSIS BY CHURN
# ------------------------------------------------------------

print("\nOUTLIER ANALYSIS BY CHURN")
print("=" * 60)

for col in numeric_cols:

    print(f"\n{col}:")

    churn_summary = df.groupby("Churn")[col].agg(
        ["min", "max", "mean", "median", "std"]
    )

    print(churn_summary.round(2))

# ------------------------------------------------------------
# 10. SAVE OUTLIER REPORT
# ------------------------------------------------------------

report_path = os.path.join(
    OUTPUT_DIR,
    "outlier_analysis_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("CUSTOMER CHURN OUTLIER ANALYSIS\n")
    file.write("=" * 60 + "\n\n")

    file.write("IQR METHOD RESULTS\n")
    file.write(iqr_df.to_string(index=False))

    file.write("\n\nZ-SCORE METHOD RESULTS\n")
    file.write(zscore_df.to_string(index=False))

    file.write("\n\nOUTLIER ANALYSIS BY CHURN\n")

    for col in numeric_cols:

        file.write(f"\n{col}\n")

        churn_summary = df.groupby("Churn")[col].agg(
            ["min", "max", "mean", "median", "std"]
        )

        file.write(churn_summary.round(2).to_string())

print("\n" + "=" * 60)
print("OUTLIER DETECTION COMPLETED!")
print("Output Folder:", OUTPUT_DIR)
print("Report:", report_path)
print("=" * 60)
