
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_engineering import build_features


RANDOM_STATE = 42
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FN_COST = 1200
FP_COST = 300


# 1. Load shared features
subscriber_ids, X, y = build_features()

numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

print("Dataset:", X.shape)
print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))
print("Churn rate:", round(y.mean(), 4))


# 2. Stratified 60/20/20 split
X_train, X_temp, y_train, y_temp, id_train, id_temp = train_test_split(
    X, y, subscriber_ids,
    test_size=0.40,
    random_state=RANDOM_STATE,
    stratify=y
)

X_val, X_test, y_val, y_test, id_val, id_test = train_test_split(
    X_temp, y_temp, id_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("\nSplit sizes:")
print("Train:", len(X_train), "Churners:", int(y_train.sum()))
print("Validation:", len(X_val), "Churners:", int(y_val.sum()))
print("Test:", len(X_test), "Churners:", int(y_test.sum()))


# 3. Preprocessing - fit only on training data
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])


# 4. Logistic Regression hyperparameter tuning
lr_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ))
])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

lr_search = GridSearchCV(
    lr_pipeline,
    {"classifier__C": [0.01, 0.1, 1, 10, 100]},
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

print("\nTuning Logistic Regression...")
lr_search.fit(X_train, y_train)

lr_model = lr_search.best_estimator_

print("Best LR parameters:", lr_search.best_params_)
print("Best LR CV F1:", lr_search.best_score_)


# 5. Random Forest hyperparameter tuning
rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    ))
])

rf_search = GridSearchCV(
    rf_pipeline,
    {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [5, 8, 12, None],
        "classifier__max_features": ["sqrt", 5, 8]
    },
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

print("\nTuning Random Forest...")
rf_search.fit(X_train, y_train)

rf_model = rf_search.best_estimator_

print("Best RF parameters:", rf_search.best_params_)
print("Best RF CV F1:", rf_search.best_score_)


# 6. Cost-based threshold selection using validation only
def calculate_cost(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    cost = FN_COST * fn + FP_COST * fp
    return cost, predictions


def find_best_threshold(model, X_data, y_data):
    probabilities = model.predict_proba(X_data)[:, 1]

    results = []

    for threshold in np.arange(0.05, 0.81, 0.01):
        cost, predictions = calculate_cost(
            y_data, probabilities, threshold
        )

        results.append((cost, threshold))

    return min(results, key=lambda item: item[0])


lr_val_cost, lr_threshold = find_best_threshold(
    lr_model, X_val, y_val
)

rf_val_cost, rf_threshold = find_best_threshold(
    rf_model, X_val, y_val
)

print("\nValidation threshold results:")
print("LR threshold:", round(lr_threshold, 2))
print("LR validation cost:", lr_val_cost)
print("RF threshold:", round(rf_threshold, 2))
print("RF validation cost:", rf_val_cost)


# 7. Select model using validation cost only
if rf_val_cost <= lr_val_cost:
    selected_model = rf_model
    selected_threshold = rf_threshold
    selected_name = "Random Forest"
else:
    selected_model = lr_model
    selected_threshold = lr_threshold
    selected_name = "Logistic Regression"

print("\nSelected model:", selected_name)
print("Selected threshold:", round(selected_threshold, 2))


# 8. Evaluate selected model once on held-out test set
test_probabilities = selected_model.predict_proba(X_test)[:, 1]

test_cost, test_predictions = calculate_cost(
    y_test, test_probabilities, selected_threshold
)

tn, fp, fn, tp = confusion_matrix(
    y_test, test_predictions, labels=[0, 1]
).ravel()

test_scores = pd.DataFrame({
    "subscriber_id": id_test.to_numpy(),
    "churn_probability": test_probabilities,
    "churned": y_test.to_numpy()
})

test_scores.to_csv(
    OUTPUT_DIR / "test_scores.csv",
    index=False
)

print("\nFINAL TEST RESULTS")
print("Accuracy:", accuracy_score(y_test, test_predictions))
print("Precision:", precision_score(y_test, test_predictions, zero_division=0))
print("Recall:", recall_score(y_test, test_predictions, zero_division=0))
print("F1:", f1_score(y_test, test_predictions, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_test, test_probabilities))
print("Confusion matrix TN, FP, FN, TP:", tn, fp, fn, tp)
print("Test cost:", test_cost)


# 9. Save selected model
model_path = OUTPUT_DIR / "churn_model.joblib"

joblib.dump({
    "model": selected_model,
    "threshold": selected_threshold,
    "model_name": selected_name
}, model_path)

# Reload and verify predictions
saved = joblib.load(model_path)
reloaded_probabilities = saved["model"].predict_proba(X_test)[:, 1]

assert np.allclose(
    test_probabilities,
    reloaded_probabilities
)

print("\nSelected model saved and reload verification passed!")
print("Model:", model_path)
print("Test scores:", OUTPUT_DIR / "test_scores.csv")
