import os
import json
import joblib
import shutil
import pandas as pd

# =====================================================
# 1. PROJECT DIRECTORY
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "outputs", "reports")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# =====================================================
# 2. LOAD FINAL MODEL EVALUATION RESULTS
# =====================================================

RESULT_PATH = os.path.join(
    REPORT_DIR,
    "final_model_evaluation.csv"
)

results = pd.read_csv(RESULT_PATH)

print("\nFINAL MODEL EVALUATION RESULTS")
print(results)

# =====================================================
# 3. IDENTIFY MODEL AND F1 SCORE COLUMNS
# =====================================================

def normalize_column(column):
    return (
        column.lower()
        .replace("_", "")
        .replace(" ", "")
        .replace("-", "")
    )

column_map = {
    normalize_column(col): col
    for col in results.columns
}

model_column = column_map.get("model")
f1_column = column_map.get("f1score")

if model_column is None or f1_column is None:
    raise ValueError(
        "Model or F1 Score column not found in evaluation CSV."
    )

# =====================================================
# 4. SELECT BEST MODEL
# =====================================================

results[f1_column] = pd.to_numeric(
    results[f1_column],
    errors="coerce"
)

results = results.dropna(subset=[f1_column])

if results.empty:
    raise ValueError("No valid F1 Score values found.")

best_row = results.loc[results[f1_column].idxmax()]

best_model_name = best_row[model_column]
best_f1_score = float(best_row[f1_column])

print("\nBEST MODEL:", best_model_name)
print("BEST F1 SCORE:", best_f1_score)

# =====================================================
# 5. LOAD SELECTED TUNED MODEL
# =====================================================

model_files = {
    "Tuned Logistic Regression":
        "tuned_logistic_regression_model.pkl",

    "Tuned Random Forest":
        "tuned_random_forest_model.pkl"
}

if best_model_name not in model_files:
    raise ValueError(
        f"Unexpected model name: {best_model_name}"
    )

best_model_path = os.path.join(
    MODEL_DIR,
    model_files[best_model_name]
)

best_model = joblib.load(best_model_path)

# =====================================================
# 6. LOAD FITTED PREPROCESSOR
# =====================================================

preprocessor_path = os.path.join(
    MODEL_DIR,
    "fitted_preprocessor.pkl"
)

preprocessor = joblib.load(preprocessor_path)

# =====================================================
# 7. SAVE FINAL MODEL
# =====================================================

final_model_path = os.path.join(
    MODEL_DIR,
    "final_churn_model.pkl"
)

joblib.dump(best_model, final_model_path)

# =====================================================
# 8. SAVE FINAL PREPROCESSOR
# =====================================================

final_preprocessor_path = os.path.join(
    MODEL_DIR,
    "final_preprocessor.pkl"
)

shutil.copy2(
    preprocessor_path,
    final_preprocessor_path
)

# =====================================================
# 9. SAVE COMPLETE PIPELINE BUNDLE
# =====================================================

final_pipeline = {
    "model": best_model,
    "preprocessor": preprocessor,
    "model_name": best_model_name
}

pipeline_path = os.path.join(
    MODEL_DIR,
    "final_churn_pipeline.pkl"
)

joblib.dump(final_pipeline, pipeline_path)

# =====================================================
# 10. SAVE MODEL METADATA
# =====================================================

metadata = {
    "project": "Customer Churn Prediction",
    "best_model": best_model_name,
    "best_f1_score": best_f1_score,
    "model_file": "final_churn_model.pkl",
    "preprocessor_file": "final_preprocessor.pkl",
    "pipeline_file": "final_churn_pipeline.pkl"
}

metadata_path = os.path.join(
    MODEL_DIR,
    "model_metadata.json"
)

with open(metadata_path, "w") as file:
    json.dump(metadata, file, indent=4)

# =====================================================
# 11. FINAL OUTPUT
# =====================================================

print("\n" + "=" * 55)
print("FINAL MODEL SAVING COMPLETED")
print("=" * 55)

print("\nBest Model:", best_model_name)
print("F1 Score:", best_f1_score)

print("\nSaved Files:")
print("1. final_churn_model.pkl")
print("2. final_preprocessor.pkl")
print("3. final_churn_pipeline.pkl")
print("4. model_metadata.json")

print("\nModel Directory:", MODEL_DIR)
print("\nPROJECT STEP 23 COMPLETED SUCCESSFULLY!")