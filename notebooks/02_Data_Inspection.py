
# ============================================================
# PROJECT: CUSTOMER CHURN PREDICTION & RETENTION SYSTEM
# PHASE 1: DATA INSPECTION
# FILE: 02_Data_Inspection.py
# ============================================================

# 1. Import Required Libraries

import os
import numpy as np
import pandas as pd


# 2. Define Project Directory

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)


# 3. Define Dataset Path

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)


# 4. Load Dataset

df = pd.read_csv(DATA_PATH)


# 5. Dataset Shape

print("\n1. DATASET SHAPE")
print("-" * 50)

print("Number of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])


# 6. Dataset Columns

print("\n2. DATASET COLUMNS")
print("-" * 50)

print(df.columns.tolist())


# 7. Dataset Information

print("\n3. DATASET INFORMATION")
print("-" * 50)

df.info()


# 8. Data Types

print("\n4. DATA TYPES")
print("-" * 50)

print(df.dtypes)


# 9. First Five Records

print("\n5. FIRST FIVE RECORDS")
print("-" * 50)

print(df.head())


# 10. Last Five Records

print("\n6. LAST FIVE RECORDS")
print("-" * 50)

print(df.tail())


# 11. Random Five Records

print("\n7. RANDOM FIVE RECORDS")
print("-" * 50)

print(df.sample(5, random_state=42))


# 12. Statistical Summary

print("\n8. STATISTICAL SUMMARY")
print("-" * 50)

print(df.describe())


# 13. Categorical Summary

print("\n9. CATEGORICAL SUMMARY")
print("-" * 50)

print(df.describe(include="object"))


# 14. Missing Values

print("\n10. MISSING VALUES")
print("-" * 50)

print(df.isnull().sum())


# 15. Total Missing Values

print("\n11. TOTAL MISSING VALUES")
print("-" * 50)

print(df.isnull().sum().sum())


# 16. Duplicate Records

print("\n12. DUPLICATE RECORDS")
print("-" * 50)

print("Total Duplicates:", df.duplicated().sum())


# 17. Unique Values

print("\n13. UNIQUE VALUES")
print("-" * 50)

print(df.nunique())


# 18. Memory Usage

print("\n14. MEMORY USAGE")
print("-" * 50)

print(df.memory_usage(deep=True))


# 19. Target Variable Distribution

print("\n15. CHURN DISTRIBUTION")
print("-" * 50)

print(df["Churn"].value_counts())


# 20. Target Variable Percentage

print("\n16. CHURN PERCENTAGE")
print("-" * 50)

print(df["Churn"].value_counts(normalize=True) * 100)


# 21. Final Message

print("\n" + "=" * 60)

print("DATA INSPECTION COMPLETED SUCCESSFULLY!")

print("=" * 60)
