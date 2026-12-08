import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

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
# 3. CREATE MODELS
# ==========================================

models = {

    "SVM": SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=True,
        class_weight="balanced",
        random_state=42
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=7,
        weights="distance",
        metric="minkowski",
        p=2,
        n_jobs=-1
    )

}


# ==========================================
# 4. TRAIN AND EVALUATE MODELS
# ==========================================

all_metrics = []

for name, model in models.items():

    print("\n" + "=" * 50)
    print(f"TRAINING {name} MODEL")
    print("=" * 50)

    # Train
    model.fit(X_train, y_train)

    print(f"\n{name} Model Trained Successfully!")

    # Predictions
    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    # Evaluation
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

    report_path = os.path.join(
        REPORT_DIR,
        f"{name.lower()}_report.txt"
    )

    with open(report_path, "w") as file:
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
            f"{name.lower()}_confusion_matrix.png"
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
            f"{name.lower()}_predictions.csv"
        ),
        index=False
    )

    # Save Model
    joblib.dump(
        model,
        os.path.join(
            MODEL_DIR,
            f"{name.lower()}_model.pkl"
        )
    )

    # Store Metrics
    all_metrics.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": roc_auc
    })


# ==========================================
# 5. MODEL METRICS COMPARISON
# ==========================================

metrics_df = pd.DataFrame(all_metrics)

metrics_df.to_csv(
    os.path.join(
        REPORT_DIR,
        "svm_knn_metrics.csv"
    ),
    index=False
)

print("\n========== SVM AND KNN COMPARISON ==========")

print(metrics_df)


# ==========================================
# 6. FINAL OUTPUT
# ==========================================

print("\nSVM and KNN Completed Successfully!")

print("\nModels saved in:", MODEL_DIR)
print("Reports saved in:", REPORT_DIR)
print("Visualizations saved in:", VISUAL_DIR)