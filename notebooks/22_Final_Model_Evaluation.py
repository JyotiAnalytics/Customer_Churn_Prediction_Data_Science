import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)


# ==========================================
# 1. PROJECT PATH
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

VISUAL_DIR = os.path.join(OUTPUT_DIR, "visualizations")
REPORT_DIR = os.path.join(OUTPUT_DIR, "reports")

os.makedirs(VISUAL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD TEST DATA
# ==========================================

X_test = joblib.load(
    os.path.join(DATA_DIR, "X_test_processed.pkl")
)

y_test = joblib.load(
    os.path.join(DATA_DIR, "y_test.pkl")
)

print("Test Data Shape:", X_test.shape)


# ==========================================
# 3. LOAD TUNED MODELS
# ==========================================

models = {

    "Tuned Logistic Regression": joblib.load(
        os.path.join(
            MODEL_DIR,
            "tuned_logistic_regression_model.pkl"
        )
    ),

    "Tuned Random Forest": joblib.load(
        os.path.join(
            MODEL_DIR,
            "tuned_random_forest_model.pkl"
        )
    )

}


# ==========================================
# 4. EVALUATE MODELS
# ==========================================

results = []

for name, model in models.items():

    print("\n" + "=" * 55)
    print(f"FINAL EVALUATION: {name}")
    print("=" * 55)

    # Predictions
    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(y_test, y_prob)

    print("\n========== PERFORMANCE ==========")

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC-AUC  :", round(roc_auc, 4))

    # Classification Report
    report = classification_report(
        y_test,
        y_pred,
        target_names=["No Churn", "Churn"],
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    report_file = name.lower().replace(" ", "_")

    with open(
        os.path.join(
            REPORT_DIR,
            f"{report_file}_final_report.txt"
        ),
        "w"
    ) as file:
        file.write(report)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Churn", "Churn"]
    )

    display.plot()

    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            VISUAL_DIR,
            f"{report_file}_confusion_matrix.png"
        )
    )

    plt.close()

    # ROC Curve
    RocCurveDisplay.from_predictions(
        y_test,
        y_prob,
        name=name
    )

    plt.title(f"{name} - ROC Curve")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            VISUAL_DIR,
            f"{report_file}_roc_curve.png"
        )
    )

    plt.close()

    # Save Predictions
    predictions = pd.DataFrame({
        "Actual_Churn": y_test.values,
        "Predicted_Churn": y_pred,
        "Churn_Probability": y_prob
    })

    predictions.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"{report_file}_final_predictions.csv"
        ),
        index=False
    )

    # Store Results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": roc_auc
    })


# ==========================================
# 5. CREATE FINAL COMPARISON
# ==========================================

final_results = pd.DataFrame(results)

final_results = final_results.sort_values(
    by="F1_Score",
    ascending=False
).reset_index(drop=True)

print("\n========== FINAL MODEL COMPARISON ==========")

print(final_results)


# ==========================================
# 6. SAVE FINAL METRICS
# ==========================================

final_results.to_csv(
    os.path.join(
        REPORT_DIR,
        "final_model_evaluation.csv"
    ),
    index=False
)


# ==========================================
# 7. IDENTIFY BEST MODEL
# ==========================================

best_model = final_results.iloc[0]

print("\n========== BEST FINAL MODEL ==========")

print("Best Model:", best_model["Model"])
print("Accuracy:", round(best_model["Accuracy"], 4))
print("Precision:", round(best_model["Precision"], 4))
print("Recall:", round(best_model["Recall"], 4))
print("F1 Score:", round(best_model["F1_Score"], 4))
print("ROC-AUC:", round(best_model["ROC_AUC"], 4))


# ==========================================
# 8. FINAL COMPARISON VISUALIZATION
# ==========================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC"
]

final_results.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Tuned Models - Final Performance Comparison")
plt.xlabel("Models")
plt.ylabel("Score")

plt.xticks(rotation=20)
plt.legend(title="Metrics")

plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUAL_DIR,
        "final_model_comparison.png"
    )
)

plt.show()


# ==========================================
# 9. FINAL OUTPUT
# ==========================================

print("\nFinal Model Evaluation Completed Successfully!")

print("Final Metrics Saved.")
print("Classification Reports Saved.")
print("Confusion Matrices Saved.")
print("ROC Curves Saved.")