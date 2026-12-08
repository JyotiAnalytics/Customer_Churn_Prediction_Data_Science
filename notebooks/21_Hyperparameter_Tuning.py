import os
import joblib
import pandas as pd

from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


# ==========================================
# 1. PROJECT PATH
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "outputs", "reports")

os.makedirs(MODEL_DIR, exist_ok=True)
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


# ==========================================
# 3. STRATIFIED K-FOLD
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ==========================================
# 4. GRID SEARCH - LOGISTIC REGRESSION
# ==========================================

print("\n========== LOGISTIC REGRESSION TUNING ==========")

lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

lr_param_grid = {
    "C": [0.01, 0.1, 1, 10, 100],
    "class_weight": [None, "balanced"],
    "solver": ["liblinear"]
}

grid_search = GridSearchCV(
    estimator=lr_model,
    param_grid=lr_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

print("\nBest Logistic Regression Parameters:")
print(grid_search.best_params_)

print("Best Logistic Regression F1 Score:")
print(round(grid_search.best_score_, 4))


# ==========================================
# 5. SAVE BEST LOGISTIC REGRESSION MODEL
# ==========================================

joblib.dump(
    grid_search.best_estimator_,
    os.path.join(
        MODEL_DIR,
        "tuned_logistic_regression_model.pkl"
    )
)


# ==========================================
# 6. RANDOM SEARCH - RANDOM FOREST
# ==========================================

print("\n========== RANDOM FOREST TUNING ==========")

rf_model = RandomForestClassifier(
    random_state=42,
    n_jobs=1
)

rf_param_distributions = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [5, 10, 15, 20, None],
    "min_samples_split": [2, 5, 10, 15],
    "min_samples_leaf": [1, 2, 4, 6],
    "max_features": ["sqrt", "log2"],
    "class_weight": [None, "balanced"]
}

random_search = RandomizedSearchCV(
    estimator=rf_model,
    param_distributions=rf_param_distributions,
    n_iter=20,
    scoring="f1",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

random_search.fit(X_train, y_train)

print("\nBest Random Forest Parameters:")
print(random_search.best_params_)

print("Best Random Forest F1 Score:")
print(round(random_search.best_score_, 4))


# ==========================================
# 7. SAVE BEST RANDOM FOREST MODEL
# ==========================================

joblib.dump(
    random_search.best_estimator_,
    os.path.join(
        MODEL_DIR,
        "tuned_random_forest_model.pkl"
    )
)


# ==========================================
# 8. COMPARE TUNING RESULTS
# ==========================================

tuning_results = pd.DataFrame({

    "Model": [
        "Logistic Regression",
        "Random Forest"
    ],

    "Best_F1_Score": [
        grid_search.best_score_,
        random_search.best_score_
    ],

    "Best_Parameters": [
        str(grid_search.best_params_),
        str(random_search.best_params_)
    ]

})

print("\n========== TUNING RESULTS ==========")

print(tuning_results)


# ==========================================
# 9. SAVE TUNING RESULTS
# ==========================================

tuning_results.to_csv(
    os.path.join(
        REPORT_DIR,
        "hyperparameter_tuning_results.csv"
    ),
    index=False
)


# ==========================================
# 10. SAVE COMPLETE CV RESULTS
# ==========================================

pd.DataFrame(
    grid_search.cv_results_
).to_csv(
    os.path.join(
        REPORT_DIR,
        "logistic_regression_grid_search_results.csv"
    ),
    index=False
)

pd.DataFrame(
    random_search.cv_results_
).to_csv(
    os.path.join(
        REPORT_DIR,
        "random_forest_random_search_results.csv"
    ),
    index=False
)


# ==========================================
# 11. FINAL OUTPUT
# ==========================================

print("\n========== HYPERPARAMETER TUNING COMPLETED ==========")

print("Tuned Logistic Regression Model Saved.")
print("Tuned Random Forest Model Saved.")
print("Tuning Reports Saved Successfully.")