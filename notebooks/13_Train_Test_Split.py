
# ============================================================
# CUSTOMER CHURN PREDICTION
# STEP 13: TRAIN TEST SPLIT & PREPROCESSING
# ============================================================

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

# ------------------------------------------------------------
# 1. PATH SETUP
# ------------------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

PROCESSED_DIR = os.path.join(
    BASE_DIR, "data", "processed"
)

MODEL_DIR = os.path.join(
    BASE_DIR, "models"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "reports",
    "train_test_split"
)

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD FEATURES AND TARGET
# ------------------------------------------------------------

X_PATH = os.path.join(
    PROCESSED_DIR,
    "X_features.csv"
)

Y_PATH = os.path.join(
    PROCESSED_DIR,
    "y_target.csv"
)

PREPROCESSOR_PATH = os.path.join(
    MODEL_DIR,
    "preprocessor.pkl"
)

X = pd.read_csv(X_PATH)

y = pd.read_csv(Y_PATH)["Churn"]

print("\nDATASET LOADED SUCCESSFULLY")
print("=" * 60)

print("X Shape:", X.shape)
print("y Shape:", y.shape)

# ------------------------------------------------------------
# 3. LOAD PREPROCESSOR
# ------------------------------------------------------------

preprocessor = joblib.load(
    PREPROCESSOR_PATH
)

print("\nPREPROCESSOR LOADED SUCCESSFULLY")

# ------------------------------------------------------------
# 4. TRAIN TEST SPLIT
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAIN TEST SPLIT COMPLETED")
print("=" * 60)

print("X_train Shape:", X_train.shape)
print("X_test Shape:", X_test.shape)

print("y_train Shape:", y_train.shape)
print("y_test Shape:", y_test.shape)

# ------------------------------------------------------------
# 5. CHECK TARGET DISTRIBUTION
# ------------------------------------------------------------

print("\nTRAINING TARGET DISTRIBUTION")
print("=" * 60)

print(
    y_train.value_counts(normalize=True) * 100
)

print("\nTESTING TARGET DISTRIBUTION")
print("=" * 60)

print(
    y_test.value_counts(normalize=True) * 100
)

# ------------------------------------------------------------
# 6. FIT AND TRANSFORM TRAINING DATA
# ------------------------------------------------------------

print("\nFITTING PREPROCESSOR ON TRAINING DATA")

X_train_processed = preprocessor.fit_transform(
    X_train
)

print("Training Data Preprocessing Completed")

# ------------------------------------------------------------
# 7. TRANSFORM TESTING DATA
# ------------------------------------------------------------

print("\nTRANSFORMING TESTING DATA")

X_test_processed = preprocessor.transform(
    X_test
)

print("Testing Data Preprocessing Completed")

# ------------------------------------------------------------
# 8. CHECK PROCESSED DATA SHAPES
# ------------------------------------------------------------

print("\nPROCESSED DATA SHAPES")
print("=" * 60)

print("X_train_processed:", X_train_processed.shape)
print("X_test_processed:", X_test_processed.shape)

# ------------------------------------------------------------
# 9. EXTRACT FEATURE NAMES
# ------------------------------------------------------------

feature_names = preprocessor.get_feature_names_out()

feature_names_path = os.path.join(
    OUTPUT_DIR,
    "processed_feature_names.txt"
)

with open(
    feature_names_path,
    "w",
    encoding="utf-8"
) as file:

    for feature in feature_names:
        file.write(str(feature) + "\n")

print("\nTOTAL PROCESSED FEATURES:", len(feature_names))

# ------------------------------------------------------------
# 10. SAVE PROCESSED DATA
# ------------------------------------------------------------

joblib.dump(
    X_train_processed,
    os.path.join(
        PROCESSED_DIR,
        "X_train_processed.pkl"
    )
)

joblib.dump(
    X_test_processed,
    os.path.join(
        PROCESSED_DIR,
        "X_test_processed.pkl"
    )
)

joblib.dump(
    y_train,
    os.path.join(
        PROCESSED_DIR,
        "y_train.pkl"
    )
)

joblib.dump(
    y_test,
    os.path.join(
        PROCESSED_DIR,
        "y_test.pkl"
    )
)

# ------------------------------------------------------------
# 11. SAVE FITTED PREPROCESSOR
# ------------------------------------------------------------

FITTED_PREPROCESSOR_PATH = os.path.join(
    MODEL_DIR,
    "fitted_preprocessor.pkl"
)

joblib.dump(
    preprocessor,
    FITTED_PREPROCESSOR_PATH
)

# ------------------------------------------------------------
# 12. SAVE SPLIT INFORMATION
# ------------------------------------------------------------

split_info = {
    "Total_Rows": len(X),
    "Training_Rows": len(X_train),
    "Testing_Rows": len(X_test),
    "Test_Size": 0.20,
    "Random_State": 42,
    "Training_Features": X_train_processed.shape[1],
    "Testing_Features": X_test_processed.shape[1]
}

split_info_path = os.path.join(
    OUTPUT_DIR,
    "split_information.txt"
)

with open(
    split_info_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("TRAIN TEST SPLIT INFORMATION\n")
    file.write("=" * 60 + "\n\n")

    for key, value in split_info.items():
        file.write(f"{key}: {value}\n")

# ------------------------------------------------------------
# 13. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("TRAIN TEST SPLIT COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("Training Rows:", len(X_train))
print("Testing Rows:", len(X_test))

print("Training Features:", X_train_processed.shape[1])
print("Testing Features:", X_test_processed.shape[1])

print("\nSaved Files:")
print("X_train_processed.pkl")
print("X_test_processed.pkl")
print("y_train.pkl")
print("y_test.pkl")
print("fitted_preprocessor.pkl")

print("\nIMPORTANT:")
print("Preprocessor fitted only on training data.")
print("Test data was transformed without fitting.")

print("=" * 60)
