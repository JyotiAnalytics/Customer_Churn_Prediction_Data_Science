import os
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. PROJECT PATH
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

REPORT_DIR = os.path.join(
    BASE_DIR, "outputs", "reports"
)

VISUAL_DIR = os.path.join(
    BASE_DIR, "outputs", "visualizations"
)

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(VISUAL_DIR, exist_ok=True)


# ==========================================
# 2. LOAD MODEL METRICS
# ==========================================

metric_files = [
    "logistic_regression_metrics.csv",
    "decision_tree_metrics.csv",
    "random_forest_metrics.csv",
    "xgboost_metrics.csv",
    "svm_knn_metrics.csv"
]

all_metrics = []

for file_name in metric_files:

    file_path = os.path.join(
        REPORT_DIR, file_name
    )

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Missing file: {file_path}. "
            "Please run the corresponding model script first."
        )

    df = pd.read_csv(file_path)

    all_metrics.append(df)


# ==========================================
# 3. COMBINE ALL METRICS
# ==========================================

comparison_df = pd.concat(
    all_metrics,
    ignore_index=True
)

print("\n========== ALL MODEL PERFORMANCE ==========")

print(comparison_df)


# ==========================================
# 4. SORT MODELS BY F1 SCORE
# ==========================================

comparison_df = comparison_df.sort_values(
    by="F1_Score",
    ascending=False
).reset_index(drop=True)

comparison_df.insert(
    0,
    "Rank",
    range(1, len(comparison_df) + 1)
)

print("\n========== MODEL RANKING ==========")

print(comparison_df)


# ==========================================
# 5. SAVE MODEL COMPARISON
# ==========================================

comparison_path = os.path.join(
    REPORT_DIR,
    "model_comparison.csv"
)

comparison_df.to_csv(
    comparison_path,
    index=False
)


# ==========================================
# 6. BEST MODEL
# ==========================================

best_model = comparison_df.iloc[0]

print("\n========== BEST MODEL ==========")

print("Model     :", best_model["Model"])
print("Accuracy  :", round(best_model["Accuracy"], 4))
print("Precision :", round(best_model["Precision"], 4))
print("Recall    :", round(best_model["Recall"], 4))
print("F1 Score  :", round(best_model["F1_Score"], 4))
print("ROC-AUC   :", round(best_model["ROC_AUC"], 4))


# ==========================================
# 7. F1 SCORE COMPARISON
# ==========================================

plt.figure(figsize=(11, 6))

plt.bar(
    comparison_df["Model"],
    comparison_df["F1_Score"]
)

plt.title("Model Comparison - F1 Score")
plt.xlabel("Machine Learning Models")
plt.ylabel("F1 Score")

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUAL_DIR,
        "model_comparison_f1_score.png"
    )
)

plt.show()


# ==========================================
# 8. ACCURACY COMPARISON
# ==========================================

plt.figure(figsize=(11, 6))

plt.bar(
    comparison_df["Model"],
    comparison_df["Accuracy"]
)

plt.title("Model Comparison - Accuracy")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUAL_DIR,
        "model_comparison_accuracy.png"
    )
)

plt.show()


# ==========================================
# 9. ROC-AUC COMPARISON
# ==========================================

plt.figure(figsize=(11, 6))

plt.bar(
    comparison_df["Model"],
    comparison_df["ROC_AUC"]
)

plt.title("Model Comparison - ROC-AUC")
plt.xlabel("Machine Learning Models")
plt.ylabel("ROC-AUC")

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUAL_DIR,
        "model_comparison_roc_auc.png"
    )
)

plt.show()


# ==========================================
# 10. ALL METRICS COMPARISON
# ==========================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC"
]

comparison_df.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(13, 7)
)

plt.title("All Machine Learning Models - Performance")
plt.xlabel("Models")
plt.ylabel("Score")

plt.xticks(rotation=30)
plt.legend(title="Metrics")

plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUAL_DIR,
        "all_models_performance_comparison.png"
    )
)

plt.show()


# ==========================================
# 11. FINAL SUMMARY
# ==========================================

print("\n========== FINAL SUMMARY ==========")

print("Total Models Compared:", len(comparison_df))

print("Best Model Based on F1 Score:",
      best_model["Model"])

print("\nComparison CSV Saved:", comparison_path)

print("\nModel Comparison Completed Successfully!")