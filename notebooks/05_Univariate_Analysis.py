
# ============================================================
# PROJECT: CUSTOMER CHURN PREDICTION & RETENTION SYSTEM
# PHASE 3: UNIVARIATE ANALYSIS
# FILE: 05_Univariate_Analysis.py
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
    "visualizations",
    "univariate_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# 5. Load Dataset

df = pd.read_csv(DATA_PATH)


print("=" * 65)
print("CUSTOMER CHURN PREDICTION & RETENTION SYSTEM")
print("UNIVARIATE ANALYSIS")
print("=" * 65)


# ============================================================
# 6. NUMERICAL COLUMNS
# ============================================================

numerical_columns = df.select_dtypes(
    include=np.number
).columns

print("\n1. NUMERICAL COLUMNS")
print(numerical_columns.tolist())


# ============================================================
# 7. CATEGORICAL COLUMNS
# ============================================================

categorical_columns = df.select_dtypes(
    include="object"
).columns

print("\n2. CATEGORICAL COLUMNS")
print(categorical_columns.tolist())


# ============================================================
# 8. DESCRIPTIVE STATISTICS
# ============================================================

print("\n3. DESCRIPTIVE STATISTICS")

for col in numerical_columns:

    print(f"\n{col}")

    print("Mean:", df[col].mean())
    print("Median:", df[col].median())
    print("Mode:", df[col].mode()[0])
    print("Variance:", df[col].var())
    print("Standard Deviation:", df[col].std())
    print("Minimum:", df[col].min())
    print("Maximum:", df[col].max())
    print("Range:", df[col].max() - df[col].min())
    print("Skewness:", df[col].skew())
    print("Kurtosis:", df[col].kurt())


# ============================================================
# 9. HISTOGRAM
# ============================================================

for col in numerical_columns:

    plt.figure(figsize=(8, 5))

    sns.histplot(
        data=df,
        x=col,
        bins=30,
        kde=False
    )

    plt.title(f"Histogram of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"01_Histogram_{col}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# 10. KDE PLOT
# ============================================================

for col in numerical_columns:

    plt.figure(figsize=(8, 5))

    sns.kdeplot(
        data=df,
        x=col,
        fill=True
    )

    plt.title(f"KDE Plot of {col}")
    plt.xlabel(col)
    plt.ylabel("Density")

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"02_KDE_{col}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# 11. BOX PLOT
# ============================================================

for col in numerical_columns:

    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x=col
    )

    plt.title(f"Box Plot of {col}")
    plt.xlabel(col)

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"03_Boxplot_{col}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# 12. COUNT PLOT
# ============================================================

for col in categorical_columns:

    plt.figure(figsize=(10, 5))

    sns.countplot(
        data=df,
        x=col,
        order=df[col].value_counts().index
    )

    plt.title(f"Count Plot of {col}")
    plt.xlabel(col)
    plt.ylabel("Count")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"04_Countplot_{col}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# 13. PIE CHART - CHURN
# ============================================================

churn_counts = df["Churn"].value_counts()

plt.figure(figsize=(7, 7))

plt.pie(
    churn_counts.values,
    labels=churn_counts.index,
    autopct="%1.2f%%",
    startangle=90
)

plt.title("Customer Churn Percentage")

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "05_Churn_Pie_Chart.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 14. VALUE COUNTS
# ============================================================

print("\n4. CATEGORICAL VALUE COUNTS")

for col in categorical_columns:

    print(f"\n{col}")

    print(df[col].value_counts())


# ============================================================
# 15. FREQUENCY DISTRIBUTION
# ============================================================

print("\n5. FREQUENCY DISTRIBUTION")

for col in numerical_columns:

    print(f"\n{col}")

    print(
        df[col].value_counts(
            bins=10
        ).sort_index()
    )


# ============================================================
# 16. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 65)

print("UNIVARIATE ANALYSIS COMPLETED SUCCESSFULLY!")

print("Output Location:", OUTPUT_DIR)

print("=" * 65)
