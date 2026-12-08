
# ============================================================
# CUSTOMER CHURN PREDICTION
# STEP 08: STATISTICAL ANALYSIS
# ============================================================

import os
import numpy as np
import pandas as pd

from scipy import stats
from scipy.stats import (
    shapiro,
    ttest_ind,
    mannwhitneyu,
    f_oneway,
    chi2_contingency,
    pearsonr,
    spearmanr
)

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
    "reports",
    "statistical_analysis"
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
# 3. DESCRIPTIVE STATISTICS
# ------------------------------------------------------------

print("\n1. DESCRIPTIVE STATISTICS")
print("=" * 60)

descriptive_stats = df.describe().T

print(descriptive_stats)

descriptive_stats.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "descriptive_statistics.csv"
    )
)

# ------------------------------------------------------------
# 4. SHAPIRO-WILK NORMALITY TEST
# ------------------------------------------------------------

print("\n2. SHAPIRO-WILK NORMALITY TEST")
print("=" * 60)

normality_results = []

numeric_cols = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

for col in numeric_cols:

    sample = df[col].dropna()

    # Shapiro-Wilk is computationally limited for very
    # large samples, so use a reproducible sample.
    if len(sample) > 5000:
        sample = sample.sample(
            n=5000,
            random_state=42
        )

    statistic, p_value = shapiro(sample)

    result = (
        "Normally Distributed"
        if p_value > 0.05
        else "Not Normally Distributed"
    )

    normality_results.append({
        "Feature": col,
        "Statistic": statistic,
        "P_Value": p_value,
        "Result": result
    })

    print(
        f"{col}: Statistic={statistic:.4f}, "
        f"P-Value={p_value:.6f}, Result={result}"
    )

normality_df = pd.DataFrame(normality_results)

normality_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "normality_test.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 5. INDEPENDENT T-TEST
# ------------------------------------------------------------

print("\n3. INDEPENDENT T-TEST")
print("=" * 60)

t_test_results = []

for col in numeric_cols:

    churn_yes = df.loc[
        df["Churn"] == "Yes", col
    ].dropna()

    churn_no = df.loc[
        df["Churn"] == "No", col
    ].dropna()

    statistic, p_value = ttest_ind(
        churn_yes,
        churn_no,
        equal_var=False
    )

    result = (
        "Significant Difference"
        if p_value < 0.05
        else "No Significant Difference"
    )

    t_test_results.append({
        "Feature": col,
        "T_Statistic": statistic,
        "P_Value": p_value,
        "Result": result
    })

    print(
        f"{col}: T-Statistic={statistic:.4f}, "
        f"P-Value={p_value:.6f}, Result={result}"
    )

pd.DataFrame(t_test_results).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "independent_t_test.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 6. MANN-WHITNEY U TEST
# ------------------------------------------------------------

print("\n4. MANN-WHITNEY U TEST")
print("=" * 60)

mann_results = []

for col in numeric_cols:

    churn_yes = df.loc[
        df["Churn"] == "Yes", col
    ].dropna()

    churn_no = df.loc[
        df["Churn"] == "No", col
    ].dropna()

    statistic, p_value = mannwhitneyu(
        churn_yes,
        churn_no,
        alternative="two-sided"
    )

    result = (
        "Significant Difference"
        if p_value < 0.05
        else "No Significant Difference"
    )

    mann_results.append({
        "Feature": col,
        "U_Statistic": statistic,
        "P_Value": p_value,
        "Result": result
    })

    print(
        f"{col}: U-Statistic={statistic:.4f}, "
        f"P-Value={p_value:.6f}, Result={result}"
    )

pd.DataFrame(mann_results).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "mann_whitney_test.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 7. ONE-WAY ANOVA
# ------------------------------------------------------------

print("\n5. ONE-WAY ANOVA")
print("=" * 60)

anova_results = []

for col in numeric_cols:

    groups = [
        group[col].dropna().values
        for _, group in df.groupby("Contract")
    ]

    statistic, p_value = f_oneway(*groups)

    result = (
        "Significant Difference"
        if p_value < 0.05
        else "No Significant Difference"
    )

    anova_results.append({
        "Feature": col,
        "F_Statistic": statistic,
        "P_Value": p_value,
        "Result": result
    })

    print(
        f"{col}: F-Statistic={statistic:.4f}, "
        f"P-Value={p_value:.6f}, Result={result}"
    )

pd.DataFrame(anova_results).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "anova_test.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 8. CHI-SQUARE TEST
# ------------------------------------------------------------

print("\n6. CHI-SQUARE TEST")
print("=" * 60)

categorical_cols = [
    col for col in df.select_dtypes(
        include="object"
    ).columns
    if col != "Churn"
]

chi_results = []

for col in categorical_cols:

    contingency_table = pd.crosstab(
        df[col],
        df["Churn"]
    )

    chi2, p_value, dof, expected = chi2_contingency(
        contingency_table
    )

    result = (
        "Significant Association"
        if p_value < 0.05
        else "No Significant Association"
    )

    chi_results.append({
        "Feature": col,
        "Chi2_Statistic": chi2,
        "P_Value": p_value,
        "Degrees_of_Freedom": dof,
        "Result": result
    })

    print(
        f"{col}: Chi2={chi2:.4f}, "
        f"P-Value={p_value:.6f}, Result={result}"
    )

pd.DataFrame(chi_results).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "chi_square_test.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 9. PEARSON CORRELATION
# ------------------------------------------------------------

print("\n7. PEARSON CORRELATION")
print("=" * 60)

pearson_results = []

for col in numeric_cols:

    statistic, p_value = pearsonr(
        df[col],
        df["Churn"].map({
            "No": 0,
            "Yes": 1
        })
    )

    pearson_results.append({
        "Feature": col,
        "Correlation": statistic,
        "P_Value": p_value
    })

    print(
        f"{col}: Correlation={statistic:.4f}, "
        f"P-Value={p_value:.6f}"
    )

pd.DataFrame(pearson_results).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "pearson_correlation.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 10. SPEARMAN CORRELATION
# ------------------------------------------------------------

print("\n8. SPEARMAN CORRELATION")
print("=" * 60)

spearman_results = []

for col in numeric_cols:

    statistic, p_value = spearmanr(
        df[col],
        df["Churn"].map({
            "No": 0,
            "Yes": 1
        })
    )

    spearman_results.append({
        "Feature": col,
        "Correlation": statistic,
        "P_Value": p_value
    })

    print(
        f"{col}: Correlation={statistic:.4f}, "
        f"P-Value={p_value:.6f}"
    )

pd.DataFrame(spearman_results).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "spearman_correlation.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 11. FINAL SUMMARY
# ------------------------------------------------------------

summary_path = os.path.join(
    OUTPUT_DIR,
    "statistical_analysis_summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("CUSTOMER CHURN STATISTICAL ANALYSIS\n")
    file.write("=" * 60 + "\n\n")

    file.write("NORMALITY TEST\n")
    file.write(normality_df.to_string(index=False))

    file.write("\n\nINDEPENDENT T-TEST\n")
    file.write(pd.DataFrame(
        t_test_results
    ).to_string(index=False))

    file.write("\n\nMANN-WHITNEY U TEST\n")
    file.write(pd.DataFrame(
        mann_results
    ).to_string(index=False))

    file.write("\n\nANOVA TEST\n")
    file.write(pd.DataFrame(
        anova_results
    ).to_string(index=False))

    file.write("\n\nCHI-SQUARE TEST\n")
    file.write(pd.DataFrame(
        chi_results
    ).to_string(index=False))

    file.write("\n\nPEARSON CORRELATION\n")
    file.write(pd.DataFrame(
        pearson_results
    ).to_string(index=False))

    file.write("\n\nSPEARMAN CORRELATION\n")
    file.write(pd.DataFrame(
        spearman_results
    ).to_string(index=False))

print("\n" + "=" * 60)
print("STATISTICAL ANALYSIS COMPLETED SUCCESSFULLY!")
print("Output Folder:", OUTPUT_DIR)
print("Summary Report:", summary_path)
print("=" * 60)
