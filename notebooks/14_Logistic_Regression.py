import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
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

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(VISUAL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD TRAIN AND TEST DATA
# ==========================================

X_train = joblib.load(
    os.path.join(DATA_DIR, "X_train_processed.pkl")
)

X_test = joblib.load(
    os.path.join(DATA_DIR, "X_test_processed.pkl")
)

y_train = joblib.load(
    os.path.join(DATA_DIR, "y_train.pkl")
)

y_test = joblib.load(
    os.path.join(DATA_DIR, "y_test.pkl")
)

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# ==========================================
# 3. CREATE LOGISTIC REGRESSION MODEL
# ==========================================

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)


# ==========================================
# 4. TRAIN MODEL
# ==========================================

model.fit(X_train, y_train)

print("\nLogistic Regression Model Trained Successfully!")


# ==========================================
# 5. MAKE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]


# ==========================================
# 6. MODEL EVALUATION
# ==========================================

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


print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))
print("ROC-AUC  :", round(roc_auc, 4))


# ==========================================
# 7. CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_test,
    y_pred,
    target_names=["No Churn", "Churn"],
    zero_division=0
)

print("\n========== CLASSIFICATION REPORT ==========")
print(report)

report_path = os.path.join(
    REPORT_DIR,
    "logistic_regression_report.txt"
)

with open(report_path, "w") as file:
    file.write(report)


# ==========================================
# 8. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn", "Churn"]
)

display.plot()

plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUAL_DIR,
        "logistic_regression_confusion_matrix.png"
    )
)

plt.show()


# ==========================================
# 9. SAVE MODEL METRICS
# ==========================================

metrics = pd.DataFrame({
    "Model": ["Logistic Regression"],
    "Accuracy": [accuracy],
    "Precision": [precision],
    "Recall": [recall],
    "F1_Score": [f1],
    "ROC_AUC": [roc_auc]
})

metrics_path = os.path.join(
    REPORT_DIR,
    "logistic_regression_metrics.csv"
)

metrics.to_csv(metrics_path, index=False)


# ==========================================
# 10. SAVE PREDICTIONS
# ==========================================

predictions = pd.DataFrame({
    "Actual_Churn": y_test.values,
    "Predicted_Churn": y_pred,
    "Churn_Probability": y_prob
})

predictions.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "logistic_regression_predictions.csv"
    ),
    index=False
)


# ==========================================
# 11. SAVE TRAINED MODEL
# ==========================================

model_path = os.path.join(
    MODEL_DIR,
    "logistic_regression_model.pkl"
)

joblib.dump(model, model_path)


# ==========================================
# 12. FINAL OUTPUT
# ==========================================

print("\n========== FILES SAVED ==========")

print("Model:", model_path)
print("Metrics:", metrics_path)
print("Report:", report_path)

print("\nLogistic Regression Completed Successfully!")