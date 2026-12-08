
# ============================================================
# PROJECT: CUSTOMER CHURN PREDICTION & RETENTION SYSTEM
# PHASE 3: BIVARIATE ANALYSIS
# FILE: 06_Bivariate_Analysis.py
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
    "bivariate_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# 5. Load Dataset

df = pd.read_csv(DATA_PATH)


print("=" * 65)
print("CUSTOMER CHURN PREDICTION & RETENTION SYSTEM")
print("BIVARIATE ANALYSIS")
print("=" * 65)


# ============================================================
# 6. DEFINE NUMERICAL AND CATEGORICAL COLUMNS
# ============================================================

numerical_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

categorical_columns = df.select_dtypes(
    include="object"
).columns.tolist()

categorical_features = [
    col for col in categorical_columns
    if col != "Churn"
]

print("\nNumerical Columns:")
print(numerical_columns)

print("\nCategorical Columns:")
print(categorical_features)


# ============================================================
# 7. NUMERICAL VS NUMERICAL
# ============================================================

print("\n1. NUMERICAL VS NUMERICAL")

print(
    df[numerical_columns].corr()
)


# Scatter Plot

numerical_pairs = [
    ("tenure", "MonthlyCharges"),
    ("tenure", "TotalCharges"),
    ("MonthlyCharges", "TotalCharges")
]

for x_col, y_col in numerical_pairs:

    plt.figure(figsize=(8, 5))

    sns.scatterplot(
        data=df,
        x=x_col,
        y=y_col,
        hue="Churn"
    )

    plt.title(f"{x_col} vs {y_col}")
    plt.xlabel(x_col)
    plt.ylabel(y_col)

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"01_Scatter_{x_col}_vs_{y_col}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# 8. NUMERICAL VS CATEGORICAL
# ============================================================

print("\n2. NUMERICAL VS CATEGORICAL")

for col in numerical_columns:

    print(f"\n{col} by Churn:")

    print(
        df.groupby("Churn")[col].agg(
            ["mean", "median", "std", "min", "max"]
        )
    )


# Box Plot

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
            f"02_Boxplot_{col}_vs_Churn.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# Violin Plot

for col in numerical_columns:

    plt.figure(figsize=(8, 5))

    sns.violinplot(
        data=df,
        x="Churn",
        y=col
    )

    plt.title(f"Violin Plot: {col} vs Churn")

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"03_Violin_{col}_vs_Churn.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# 9. CATEGORICAL VS CATEGORICAL
# ============================================================

print("\n3. CATEGORICAL VS CATEGORICAL")

for col in categorical_features:

    print(f"\n{col} vs Churn:")

    print(
        pd.crosstab(
            df[col],
            df["Churn"]
        )
    )


# Count Plot

selected_columns = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "gender",
    "Partner",
    "Dependents"
]

for col in selected_columns:

    plt.figure(figsize=(10, 5))

    sns.countplot(
        data=df,
        x=col,
        hue="Churn"
    )

    plt.title(f"{col} vs Churn")
    plt.xlabel(col)
    plt.ylabel("Number of Customers")

    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"04_Countplot_{col}_vs_Churn.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# 10. CHURN RATE ANALYSIS
# ============================================================

print("\n4. CHURN RATE ANALYSIS")

for col in selected_columns:

    churn_rate = pd.crosstab(
        df[col],
        df["Churn"],
        normalize="index"
    ) * 100

    print(f"\nChurn Rate by {col}:")

    print(churn_rate.round(2))


# ============================================================
# 11. BAR PLOT - AVERAGE MONTHLY CHARGES
# ============================================================

plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x="Churn",
    y="MonthlyCharges",
    errorbar=None
)

plt.title("Average Monthly Charges by Churn")
plt.xlabel("Churn")
plt.ylabel("Average Monthly Charges")

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "05_Average_MonthlyCharges_by_Churn.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 12. CHURN RATE BY CONTRACT
# ============================================================

contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

contract_churn["Yes"].plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "06_Churn_Rate_by_Contract.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 13. CORRELATION ANALYSIS
# ============================================================

correlation = df[
    numerical_columns
].corr()

print("\n5. CORRELATION MATRIX")

print(correlation)


# Correlation Heatmap

plt.figure(figsize=(9, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Numerical Features Correlation")

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "07_Bivariate_Correlation_Heatmap.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 14. FINAL BUSINESS INSIGHTS
# ============================================================

print("\n6. BUSINESS INSIGHTS")

print("\nAverage Tenure by Churn:")

print(
    df.groupby("Churn")["tenure"].mean()
)

print("\nAverage Monthly Charges by Churn:")

print(
    df.groupby("Churn")["MonthlyCharges"].mean()
)

print("\nAverage Total Charges by Churn:")

print(
    df.groupby("Churn")["TotalCharges"].mean()
)


# ============================================================
# 15. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 65)

print("BIVARIATE ANALYSIS COMPLETED SUCCESSFULLY!")

print("Output Location:", OUTPUT_DIR)

print("=" * 65)
