import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier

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
# 3. CREATE RANDOM FOREST MODEL
# ==========================================

model = RandomForestClassifier(
    n_estimators=200,
    criterion="gini",
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=4,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)


# ==========================================
# 4. TRAIN MODEL
# ==========================================

model.fit(X_train, y_train)

print("\nRandom Forest Model Trained Successfully!")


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
    os.path.join(REPORT_DIR, "random_forest_report.txt"),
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

plt.title("Random Forest - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUAL_DIR,
        "random_forest_confusion_matrix.png"
    )
)

plt.show()


# ==========================================
# 9. SAVE METRICS
# ==========================================

metrics = pd.DataFrame({
    "Model": ["Random Forest"],
    "Accuracy": [accuracy],
    "Precision": [precision],
    "Recall": [recall],
    "F1_Score": [f1],
    "ROC_AUC": [roc_auc]
})

metrics.to_csv(
    os.path.join(REPORT_DIR, "random_forest_metrics.csv"),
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
    os.path.join(OUTPUT_DIR, "random_forest_predictions.csv"),
    index=False
)


# ==========================================
# 11. FEATURE IMPORTANCE
# ==========================================

feature_names = [
    f"Feature_{i}"
    for i in range(X_train.shape[1])
]

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

feature_importance.to_csv(
    os.path.join(
        REPORT_DIR,
        "random_forest_feature_importance.csv"
    ),
    index=False
)

print("\nTop 10 Important Features:")
print(feature_importance.head(10))

# ==========================================
# 12. FEATURE IMPORTANCE VISUALIZATION
# ==========================================

top_features = feature_importance.head(10).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Random Forest - Top 10 Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")

plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUAL_DIR,
        "random_forest_feature_importance.png"
    )
)

plt.show()


# ==========================================
# 13. SAVE MODEL
# ==========================================

joblib.dump(
    model,
    os.path.join(MODEL_DIR, "random_forest_model.pkl")
)


# ==========================================
# 14. FINAL OUTPUT
# ==========================================

print("\nRandom Forest Completed Successfully!")

print("Model saved successfully.")
print("Metrics and reports saved successfully.")