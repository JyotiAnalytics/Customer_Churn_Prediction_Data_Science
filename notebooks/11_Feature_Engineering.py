
# ============================================================
# CUSTOMER CHURN PREDICTION
# STEP 11: FEATURE ENGINEERING
# ============================================================

import os
import numpy as np
import pandas as pd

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
    "feature_engineering"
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

print("Original Shape:", df.shape)
print(df.head())

# ------------------------------------------------------------
# 3. CREATE BINARY FEATURES
# ------------------------------------------------------------

print("\n1. CREATING BINARY FEATURES")
print("=" * 60)

binary_mapping = {
    "Yes": 1,
    "No": 0
}

binary_cols = [
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling"
]

for col in binary_cols:

    df[col + "_Binary"] = df[col].map(
        binary_mapping
    )

print(df[
    [col + "_Binary" for col in binary_cols]
].head())

# ------------------------------------------------------------
# 4. SENIOR CITIZEN FEATURE
# ------------------------------------------------------------

df["IsSeniorCitizen"] = df["SeniorCitizen"].astype(int)

print("\nSenior Citizen Feature Created")

# ------------------------------------------------------------
# 5. TENURE GROUP
# ------------------------------------------------------------

print("\n2. CREATING TENURE GROUP")

df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=[
        "0-12 Months",
        "13-24 Months",
        "25-48 Months",
        "49-72 Months"
    ]
)

print(df["TenureGroup"].value_counts())

# ------------------------------------------------------------
# 6. MONTHLY CHARGES CATEGORY
# ------------------------------------------------------------

print("\n3. CREATING MONTHLY CHARGE CATEGORY")

df["MonthlyChargeCategory"] = pd.cut(
    df["MonthlyCharges"],
    bins=[0, 30, 60, 90, 120, np.inf],
    labels=[
        "Low",
        "Medium",
        "High",
        "Very High",
        "Premium"
    ],
    include_lowest=True
)

print(
    df["MonthlyChargeCategory"].value_counts()
)

# ------------------------------------------------------------
# 7. TOTAL SERVICES COUNT
# ------------------------------------------------------------

print("\n4. CREATING TOTAL SERVICES FEATURE")

service_columns = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]

service_indicators = pd.DataFrame(index=df.index)

for col in service_columns:

    service_indicators[col] = (
        df[col] == "Yes"
    ).astype(int)

# Internet service is represented by DSL/Fiber optic/No
service_indicators["InternetService"] = (
    df["InternetService"] != "No"
).astype(int)

df["TotalServices"] = service_indicators.sum(axis=1)

print(
    df["TotalServices"].value_counts().sort_index()
)

# ------------------------------------------------------------
# 8. INTERNET SERVICE FEATURE
# ------------------------------------------------------------

print("\n5. CREATING INTERNET SERVICE FEATURE")

df["HasInternetService"] = (
    df["InternetService"] != "No"
).astype(int)

# ------------------------------------------------------------
# 9. CONTRACT FEATURES
# ------------------------------------------------------------

print("\n6. CREATING CONTRACT FEATURES")

df["IsMonthToMonth"] = (
    df["Contract"] == "Month-to-month"
).astype(int)

df["IsLongTermContract"] = (
    df["Contract"].isin(
        ["One year", "Two year"]
    )
).astype(int)

# ------------------------------------------------------------
# 10. PAYMENT FEATURES
# ------------------------------------------------------------

print("\n7. CREATING PAYMENT FEATURES")

df["IsAutomaticPayment"] = (
    df["PaymentMethod"].isin([
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ])
).astype(int)

# ------------------------------------------------------------
# 11. CHARGES PER TENURE MONTH
# ------------------------------------------------------------

print("\n8. CREATING AVERAGE CHARGES FEATURE")

df["AverageChargesPerTenureMonth"] = np.where(
    df["tenure"] > 0,
    df["TotalCharges"] / df["tenure"],
    np.nan
)

# ------------------------------------------------------------
# 12. CUSTOMER VALUE CATEGORY
# ------------------------------------------------------------

print("\n9. CREATING CUSTOMER VALUE CATEGORY")

df["CustomerValueCategory"] = pd.cut(
    df["TotalCharges"],
    bins=[-np.inf, 1000, 3000, 6000, np.inf],
    labels=[
        "Low Value",
        "Medium Value",
        "High Value",
        "Premium Value"
    ]
)

print(
    df["CustomerValueCategory"].value_counts()
)

# ------------------------------------------------------------
# 13. FEATURE ANALYSIS
# ------------------------------------------------------------

print("\n10. FEATURE ANALYSIS")
print("=" * 60)

new_features = [
    "Partner_Binary",
    "Dependents_Binary",
    "PhoneService_Binary",
    "PaperlessBilling_Binary",
    "IsSeniorCitizen",
    "TenureGroup",
    "MonthlyChargeCategory",
    "TotalServices",
    "HasInternetService",
    "IsMonthToMonth",
    "IsLongTermContract",
    "IsAutomaticPayment",
    "AverageChargesPerTenureMonth",
    "CustomerValueCategory"
]

print("\nNew Features:")
print(new_features)

print("\nNew Feature Summary:")

print(
    df[new_features].describe(include="all")
)

# ------------------------------------------------------------
# 14. CHURN ANALYSIS USING NEW FEATURES
# ------------------------------------------------------------

print("\n11. CHURN ANALYSIS")
print("=" * 60)

for col in [
    "TenureGroup",
    "MonthlyChargeCategory",
    "CustomerValueCategory"
]:

    churn_analysis = pd.crosstab(
        df[col],
        df["Churn"],
        normalize="index"
    ) * 100

    print(f"\nChurn Analysis: {col}")
    print(churn_analysis.round(2))

    churn_analysis.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"{col}_churn_analysis.csv"
        )
    )

# ------------------------------------------------------------
# 15. SAVE FEATURE ENGINEERED DATASET
# ------------------------------------------------------------

FEATURED_DATA_PATH = os.path.join(
    PROCESSED_DIR,
    "customer_churn_featured.csv"
)

df.to_csv(
    FEATURED_DATA_PATH,
    index=False
)

print("\nFEATURE ENGINEERED DATASET SAVED")
print(FEATURED_DATA_PATH)

# ------------------------------------------------------------
# 16. SAVE FEATURE ENGINEERING REPORT
# ------------------------------------------------------------

report_path = os.path.join(
    OUTPUT_DIR,
    "feature_engineering_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("CUSTOMER CHURN FEATURE ENGINEERING REPORT\n")
    file.write("=" * 60 + "\n\n")

    file.write(
        f"Original Dataset Shape: {pd.read_csv(DATA_PATH).shape}\n"
    )

    file.write(
        f"Featured Dataset Shape: {df.shape}\n\n"
    )

    file.write("NEW FEATURES CREATED:\n")

    for feature in new_features:
        file.write(f"- {feature}\n")

    file.write("\nFEATURE SUMMARY:\n")
    file.write(
        df[new_features].describe(
            include="all"
        ).to_string()
    )

print("\n" + "=" * 60)
print("FEATURE ENGINEERING COMPLETED!")
print("Original Shape:", pd.read_csv(DATA_PATH).shape)
print("New Shape:", df.shape)
print("Output:", FEATURED_DATA_PATH)
print("Report:", report_path)
print("=" * 60)
