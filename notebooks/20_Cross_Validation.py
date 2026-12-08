import os
import joblib
import pandas as pd

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from xgboost import XGBClassifier


# ==========================================
# 1. PROJECT PATH
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
REPORT_DIR = os.path.join(BASE_DIR, "outputs", "reports")

os.makedirs(REPORT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD TRAINING DATA
# ==========================================

X_train = joblib.load(
    os.path.join(DATA_DIR, "X_train_processed.pkl")
)

y_train = joblib.load(
    os.path.join(DATA_DIR, "y_train.pkl")
)

print("Training Shape:", X_train.shape)
print("Target Shape:", y_train.shape)


# ==========================================
# 3. HANDLE CLASS IMBALANCE
# ==========================================

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

print("\nNegative Class:", negative_count)
print("Positive Class:", positive_count)


# ==========================================
# 4. CREATE MACHINE LEARNING MODELS
# ==========================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=4,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    ),

    "SVM": SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=False,
        class_weight="balanced",
        random_state=42
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=7,
        weights="distance",
        metric="minkowski",
        p=2,
        n_jobs=1
    )

}


# ==========================================
# 5. STRATIFIED K-FOLD
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ==========================================
# 6. EVALUATION METRICS
# ==========================================

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}


# ==========================================
# 7. CROSS VALIDATION
# ==========================================

results = []

for name, model in models.items():

    print("\n" + "=" * 55)
    print(f"RUNNING CROSS VALIDATION: {name}")
    print("=" * 55)

    scores = cross_validate(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1,
        error_score="raise"
    )

    result = {
        "Model": name,

        "Accuracy_Mean": scores["test_accuracy"].mean(),
        "Accuracy_Std": scores["test_accuracy"].std(),

        "Precision_Mean": scores["test_precision"].mean(),
        "Precision_Std": scores["test_precision"].std(),

        "Recall_Mean": scores["test_recall"].mean(),
        "Recall_Std": scores["test_recall"].std(),

        "F1_Mean": scores["test_f1"].mean(),
        "F1_Std": scores["test_f1"].std(),

        "ROC_AUC_Mean": scores["test_roc_auc"].mean(),
        "ROC_AUC_Std": scores["test_roc_auc"].std()
    }

    results.append(result)

    print("Accuracy :", round(result["Accuracy_Mean"], 4))
    print("Precision:", round(result["Precision_Mean"], 4))
    print("Recall   :", round(result["Recall_Mean"], 4))
    print("F1 Score :", round(result["F1_Mean"], 4))
    print("ROC-AUC  :", round(result["ROC_AUC_Mean"], 4))


# ==========================================
# 8. CREATE RESULTS DATAFRAME
# ==========================================

cv_results = pd.DataFrame(results)

cv_results = cv_results.sort_values(
    by="F1_Mean",
    ascending=False
).reset_index(drop=True)

print("\n========== CROSS VALIDATION RESULTS ==========")

print(cv_results)


# ==========================================
# 9. SAVE RESULTS
# ==========================================

output_path = os.path.join(
    REPORT_DIR,
    "cross_validation_results.csv"
)

cv_results.to_csv(
    output_path,
    index=False
)


# ==========================================
# 10. BEST MODEL
# ==========================================

best_model = cv_results.iloc[0]

print("\n========== BEST MODEL ==========")

print("Model:", best_model["Model"])
print("Mean F1 Score:", round(best_model["F1_Mean"], 4))
print("Mean ROC-AUC:", round(best_model["ROC_AUC_Mean"], 4))


# ==========================================
# 11. FINAL OUTPUT
# ==========================================

print("\nCross Validation Completed Successfully!")

print("Results Saved:", output_path)