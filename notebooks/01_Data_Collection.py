
# ============================================================
# PROJECT: CUSTOMER CHURN PREDICTION & RETENTION SYSTEM
# PHASE 1: DATA COLLECTION
# FILE: 01_Data_Collection.py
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


# 4. Check Dataset Exists

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )


# 5. Load Dataset

df = pd.read_csv(DATA_PATH)


# 6. Display Dataset Information

print("=" * 60)
print("CUSTOMER CHURN PREDICTION & RETENTION SYSTEM")
print("PHASE 1: DATA COLLECTION")
print("=" * 60)


# 7. Display First Five Records

print("\nFirst 5 Records:")
print(df.head())


# 8. Display Last Five Records

print("\nLast 5 Records:")
print(df.tail())


# 9. Dataset Loading Confirmation

print("\nDataset Loaded Successfully!")

print("\nTotal Rows:", df.shape[0])
print("Total Columns:", df.shape[1])


print("\nDataset Collection Completed Successfully!")

print("=" * 60)
