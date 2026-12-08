
# PHASE 3: DATA CLEANING
# FILE: 03_Data_Cleaning.py


# 1. Import Required Libraries

import os
import numpy as np
import pandas as pd


# 2. Define Project Directory

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)


# 3. Define Input and Output Paths

RAW_PATH = os.path.join(
    BASE_DIR,
    "data",
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

CLEANED_PATH = os.path.join(
    OUTPUT_DIR,
    "customer_churn_cleaned.csv"
)


# 4. Load Dataset

df = pd.read_csv(RAW_PATH)

print("=" * 60)
print("CUSTOMER CHURN PREDICTION")
print("DATA CLEANING")
print("=" * 60)

print("\nOriginal Dataset Shape:", df.shape)


# 5. Check Missing Values

print("\n1. MISSING VALUES BEFORE CLEANING")

print(df.isnull().sum())


# 6. Handle Empty Strings

df = df.replace(r"^\s*$", np.nan, regex=True)

print("\n2. Empty Strings Converted Into NaN")


# 7. Convert TotalCharges Into Numeric

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

print("\n3. TotalCharges Data Type:")
print(df["TotalCharges"].dtype)


# 8. Check Missing Values Again

print("\n4. MISSING VALUES AFTER TYPE CONVERSION")

print(df.isnull().sum())


# 9. Handle Missing Values

df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

print("\n5. Missing Values Handled Successfully")


# 10. Check Duplicate Records

print("\n6. DUPLICATE RECORDS")

print("Before:", df.duplicated().sum())

df.drop_duplicates(inplace=True)

print("After:", df.duplicated().sum())


# 11. Check Duplicate Customer IDs

print("\n7. DUPLICATE CUSTOMER IDs")

print(df["customerID"].duplicated().sum())


# 12. Check Inconsistent Values

print("\n8. UNIQUE VALUES IN CATEGORICAL COLUMNS")

categorical_columns = df.select_dtypes(
    include="object"
).columns

for col in categorical_columns:
    print(f"\n{col}:")
    print(df[col].unique())


# 13. Remove Unnecessary Customer ID Column

df.drop(columns=["customerID"], inplace=True)

print("\n9. customerID Column Removed")


# 14. Final Missing Values Check

print("\n10. FINAL MISSING VALUES")

print(df.isnull().sum().sum())


# 15. Final Duplicate Check

print("\n11. FINAL DUPLICATES")

print(df.duplicated().sum())


# 16. Final Dataset Information

print("\n12. FINAL DATASET SHAPE")

print(df.shape)


print("\n13. FINAL DATA TYPES")

print(df.dtypes)


# 17. Save Cleaned Dataset

df.to_csv(CLEANED_PATH, index=False)

print("\n14. CLEANED DATASET SAVED SUCCESSFULLY!")

print("Saved Location:", CLEANED_PATH)


# 18. Final Message

print("\n" + "=" * 60)

print("DATA CLEANING COMPLETED SUCCESSFULLY!")

print("=" * 60)
