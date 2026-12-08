# ============================================================
# CUSTOMER CHURN PREDICTION
# STEP 12: DATA PREPROCESSING
# ============================================================

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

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
    "customer_churn_featured.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "reports",
    "data_preprocessing"
)

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("\nDATASET LOADED SUCCESSFULLY")
print("=" * 60)

print("Dataset Shape:", df.shape)
print(df.head())

# ------------------------------------------------------------
# 3. REMOVE REDUNDANT FEATURES
# ------------------------------------------------------------

# These columns duplicate information already available
# in their original categorical columns.

redundant_cols = [
    "Partner_Binary",
    "Dependents_Binary",
    "PhoneService_Binary",
    "PaperlessBilling_Binary"
]

df.drop(
    columns=redundant_cols,
    inplace=True,
    errors="ignore"
)

print("\nRedundant Features Removed")

# ------------------------------------------------------------
# 4. SEPARATE FEATURES AND TARGET
# ------------------------------------------------------------

X = df.drop(
    columns=["Churn"]
)

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

if y.isnull().any():
    raise ValueError(
        "Unexpected values found in Churn target column."
    )

print("\nFEATURE MATRIX SHAPE:", X.shape)
print("TARGET SHAPE:", y.shape)

print("\nTarget Distribution:")
print(y.value_counts())

# ------------------------------------------------------------
# 5. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# ------------------------------------------------------------

numeric_features = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\nNUMERICAL FEATURES")
print("=" * 60)
print(numeric_features)

print("\nCATEGORICAL FEATURES")
print("=" * 60)
print(categorical_features)

# ------------------------------------------------------------
# 6. NUMERICAL PREPROCESSING PIPELINE
# ------------------------------------------------------------

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)

# ------------------------------------------------------------
# 7. CATEGORICAL PREPROCESSING PIPELINE
# ------------------------------------------------------------

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)

# ------------------------------------------------------------
# 8. COLUMN TRANSFORMER
# ------------------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numeric_pipeline,
            numeric_features
        ),
        (
            "cat",
            categorical_pipeline,
            categorical_features
        )
    ],
    remainder="drop"
)

print("\nPREPROCESSING PIPELINE CREATED")
print(preprocessor)

# ------------------------------------------------------------
# 9. SAVE FEATURES AND TARGET SEPARATELY
# ------------------------------------------------------------

X_PATH = os.path.join(
    PROCESSED_DIR,
    "X_features.csv"
)

Y_PATH = os.path.join(
    PROCESSED_DIR,
    "y_target.csv"
)

X.to_csv(
    X_PATH,
    index=False
)

y.to_frame(
    name="Churn"
).to_csv(
    Y_PATH,
    index=False
)

# ------------------------------------------------------------
# 10. SAVE PREPROCESSOR
# ------------------------------------------------------------

PREPROCESSOR_PATH = os.path.join(
    MODEL_DIR,
    "preprocessor.pkl"
)

joblib.dump(
    preprocessor,
    PREPROCESSOR_PATH
)

# ------------------------------------------------------------
# 11. SAVE FEATURE INFORMATION
# ------------------------------------------------------------

feature_info = {
    "Numerical_Features": numeric_features,
    "Categorical_Features": categorical_features,
    "Target_Column": "Churn",
    "Target_Mapping": {
        "No": 0,
        "Yes": 1
    }
}

feature_info_path = os.path.join(
    OUTPUT_DIR,
    "feature_information.txt"
)

with open(
    feature_info_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("DATA PREPROCESSING FEATURE INFORMATION\n")
    file.write("=" * 60 + "\n\n")

    file.write("NUMERICAL FEATURES:\n")

    for col in numeric_features:
        file.write(f"- {col}\n")

    file.write("\nCATEGORICAL FEATURES:\n")

    for col in categorical_features:
        file.write(f"- {col}\n")

    file.write("\nTARGET COLUMN: Churn\n")
    file.write("No = 0\n")
    file.write("Yes = 1\n")

# ------------------------------------------------------------
# 12. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("DATA PREPROCESSING SETUP COMPLETED!")
print("=" * 60)

print("Original Dataset Shape:", df.shape)
print("Feature Matrix Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nSaved Files:")
print("X Features:", X_PATH)
print("Y Target:", Y_PATH)
print("Preprocessor:", PREPROCESSOR_PATH)
print("Feature Information:", feature_info_path)

print("\nIMPORTANT:")
print(
    "Preprocessor is saved but NOT fitted yet."
)
print(
    "It will be fitted only on training data "
    "in the next step to prevent data leakage."
)

print("=" * 60)
