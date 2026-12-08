# ============================================================
# PROJECT: CUSTOMER CHURN PREDICTION & RETENTION SYSTEM
# PHASE 3: EXPLORATORY DATA ANALYSIS
# FILE: 04_Exploratory_Data_Analysis.py
# ============================================================


# 1. Import Required Libraries

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# 2. Define Project Directory

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)


# 3. Define Dataset Path

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "customer_churn_cleaned.csv"
)


# 4. Create Output Directory

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "visualizations"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# 5. Load Dataset

df = pd.read_csv(DATA_PATH)


print("=" * 70)
print("CUSTOMER CHURN PREDICTION & RETENTION SYSTEM")
print("PHASE 3: EXPLORATORY DATA ANALYSIS")
print("=" * 70)


# ============================================================
# 6. DATASET OVERVIEW
# ============================================================

print("\n1. DATASET OVERVIEW")
print("-" * 50)

print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nFirst 5 Records:")
print(df.head())


# ============================================================
# 7. STATISTICAL SUMMARY
# ============================================================

print("\n2. STATISTICAL SUMMARY")
print("-" * 50)

print(df.describe())


# ============================================================
# 8. NUMERICAL COLUMNS ANALYSIS
# ============================================================

print("\n3. NUMERICAL COLUMNS ANALYSIS")
print("-" * 50)

numerical_columns = df.select_dtypes(
    include=np.number
).columns

print("Numerical Columns:")
print(numerical_columns.tolist())

for col in numerical_columns:

    print(f"\n{col} Statistics:")

    print("Mean:", df[col].mean())
    print("Median:", df[col].median())
    print("Standard Deviation:", df[col].std())
    print("Minimum:", df[col].min())
    print("Maximum:", df[col].max())


# ============================================================
# 9. CATEGORICAL COLUMNS ANALYSIS
# ============================================================

print("\n4. CATEGORICAL COLUMNS ANALYSIS")
print("-" * 50)

categorical_columns = df.select_dtypes(
    include="object"
).columns

print("Categorical Columns:")
print(categorical_columns.tolist())

for col in categorical_columns:

    print(f"\n{col} Value Counts:")

    print(df[col].value_counts())


# ============================================================
# 10. CHURN DISTRIBUTION
# ============================================================

print("\n5. CHURN DISTRIBUTION")
print("-" * 50)

print(df["Churn"].value_counts())

print("\nChurn Percentage:")

print(
    df["Churn"].value_counts(normalize=True) * 100
)


# ============================================================
# 11. CHURN COUNT PLOT
# ============================================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Churn"
)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.savefig(
    os.path.join(OUTPUT_DIR, "01_Churn_Distribution.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 12. NUMERICAL DISTRIBUTION
# ============================================================

for col in numerical_columns:

    plt.figure(figsize=(8, 5))

    sns.histplot(
        data=df,
        x=col,
        kde=True
    )

    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"02_{col}_Distribution.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# 13. CATEGORICAL DISTRIBUTION
# ============================================================

for col in categorical_columns:

    plt.figure(figsize=(10, 5))

    sns.countplot(
        data=df,
        x=col,
        order=df[col].value_counts().index
    )

    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Count")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"03_{col}_Distribution.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# 14. CHURN BY NUMERICAL FEATURES
# ============================================================

for col in numerical_columns:

    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x="Churn",
        y=col
    )

    plt.title(f"{col} vs Churn")
    plt.xlabel("Churn")
    plt.ylabel(col)

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"04_{col}_vs_Churn.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# 15. CHURN BY CATEGORICAL FEATURES
# ============================================================

for col in categorical_columns:

    if col != "Churn":

        churn_rate = pd.crosstab(
            df[col],
            df["Churn"],
            normalize="index"
        ) * 100

        print(f"\nChurn Rate by {col}:")

        print(churn_rate.round(2))


# ============================================================
# 16. CORRELATION ANALYSIS
# ============================================================

print("\n6. CORRELATION MATRIX")
print("-" * 50)

correlation = df.select_dtypes(
    include=np.number
).corr()

print(correlation)


# ============================================================
# 17. CORRELATION HEATMAP
# ============================================================

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Numerical Features Correlation Heatmap")

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "05_Correlation_Heatmap.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 18. CHURN BUSINESS INSIGHTS
# ============================================================

print("\n7. BUSINESS INSIGHTS")
print("-" * 50)

print(
    "\nAverage Tenure by Churn:"
)

print(
    df.groupby("Churn")["tenure"].mean()
)

print(
    "\nAverage Monthly Charges by Churn:"
)

print(
    df.groupby("Churn")["MonthlyCharges"].mean()
)

print(
    "\nAverage Total Charges by Churn:"
)

print(
    df.groupby("Churn")["TotalCharges"].mean()
)


# ============================================================
# 19. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)

print("EXPLORATORY DATA ANALYSIS COMPLETED SUCCESSFULLY!")

print("Visualization Folder:", OUTPUT_DIR)

print("=" * 70)