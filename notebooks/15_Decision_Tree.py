import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier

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

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


# ==========================================
# 3. CREATE DECISION TREE MODEL
# ==========================================

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)


# ==========================================
# 4. TRAIN MODEL
# ==========================================

model.fit(X_train, y_train)

print("\nDecision Tree Model Trained Successfully!")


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

with open(
    os.path.join(REPORT_DIR, "decision_tree_report.txt"),
    "w"
) as file:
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

plt.title("Decision Tree - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUAL_DIR,
        "decision_tree_confusion_matrix.png"
    )
)

plt.show()


# ==========================================
# 9. SAVE METRICS
# ==========================================

metrics = pd.DataFrame({
    "Model": ["Decision Tree"],
    "Accuracy": [accuracy],
    "Precision": [precision],
    "Recall": [recall],
    "F1_Score": [f1],
    "ROC_AUC": [roc_auc]
})

metrics.to_csv(
    os.path.join(REPORT_DIR, "decision_tree_metrics.csv"),
    index=False
)


# ==========================================
# 10. SAVE PREDICTIONS
# ==========================================

predictions = pd.DataFrame({
    "Actual_Churn": y_test.values,
    "Predicted_Churn": y_pred,
    "Churn_Probability": y_prob
})

predictions.to_csv(
    os.path.join(OUTPUT_DIR, "decision_tree_predictions.csv"),
    index=False
)


# ==========================================
# 11. SAVE MODEL
# ==========================================

joblib.dump(
    model,
    os.path.join(MODEL_DIR, "decision_tree_model.pkl")
)


# ==========================================
# 12. FEATURE IMPORTANCE
# ==========================================

feature_importance = pd.DataFrame({
    "Feature": [
        f"Feature_{i}" for i in range(X_train.shape[1])
    ],
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

feature_importance.to_csv(
    os.path.join(REPORT_DIR, "decision_tree_feature_importance.csv"),
    index=False
)

print("\nTop 10 Important Features:")
print(feature_importance.head(10))


# ==========================================
# 13. FINAL OUTPUT
# ==========================================

print("\nDecision Tree Completed Successfully!")
print("Model and evaluation results saved.")