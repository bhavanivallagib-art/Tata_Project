
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "clean" / "subscribers.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH)

# Seven predictors
numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
]

categorical_features = [
    "payment_mode",
    "auto_renew",
]

features = numeric_features + categorical_features
target = "next_cycle_recharge_inr"

# Use only non-churned subscribers with a known target
data = df.loc[
    (df["churned"] == 0) & df[target].notna(),
    features + [target]
].copy()

X = data[features]
y = data[target]

print("Spend prediction dataset:", data.shape)
print("Number of predictors:", len(features))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])


def evaluate_model(name, model, X_test, y_test):
    """Evaluate a regression model using R2, MAE and RMSE."""
    predictions = model.predict(X_test)

    return {
        "model": name,
        "R2": r2_score(y_test, predictions),
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions))
    }


# Linear Regression
linear_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

linear_model.fit(X_train, y_train)

# Ridge Regression with cross-validation
ridge_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Ridge())
])

alpha_values = [
    0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100
]

ridge_search = GridSearchCV(
    ridge_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
    n_jobs=-1
)

ridge_search.fit(X_train, y_train)
ridge_model = ridge_search.best_estimator_

# Lasso Regression with cross-validation
lasso_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Lasso(max_iter=10000))
])

lasso_search = GridSearchCV(
    lasso_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
    n_jobs=-1
)

lasso_search.fit(X_train, y_train)
lasso_model = lasso_search.best_estimator_

# Compare models
results = [
    evaluate_model("Linear Regression", linear_model, X_test, y_test),
    evaluate_model("Ridge Regression", ridge_model, X_test, y_test),
    evaluate_model("Lasso Regression", lasso_model, X_test, y_test)
]

results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_DIR / "spend_model_comparison.csv", index=False)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

print("\nBest Ridge alpha:", ridge_search.best_params_["model__alpha"])
print("Best Lasso alpha:", lasso_search.best_params_["model__alpha"])

# Save best model based on test R2 for later prediction
best_name = results_df.loc[results_df["R2"].idxmax(), "model"]

best_models = {
    "Linear Regression": linear_model,
    "Ridge Regression": ridge_model,
    "Lasso Regression": lasso_model
}

best_model = best_models[best_name]

joblib.dump(
    best_model,
    OUTPUT_DIR / "spend_prediction_model.joblib"
)

print("\nSelected model:", best_name)
print("Saved spend_prediction_model.joblib")

# Coefficient stability experiment
def get_hours_coefficient(model):
    """Return the standardized coefficient for weekly viewing hours."""
    names = model.named_steps["preprocessor"].get_feature_names_out()
    coefficients = model.named_steps["model"].coef_

    index = list(names).index("num__hours_watched_per_week")
    return float(coefficients[index])


# Ridge with alpha 30 for stability comparison
ridge_30 = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Ridge(alpha=30))
])

stability_results = {
    "Linear Regression": [],
    "Ridge alpha 30": []
}

for random_state in range(5):
    X_sample = X_train.sample(frac=0.80, random_state=random_state)
    y_sample = y_train.loc[X_sample.index]

    linear_sample = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ])

    ridge_sample = Pipeline([
        ("preprocessor", preprocessor),
        ("model", Ridge(alpha=30))
    ])

    linear_sample.fit(X_sample, y_sample)
    ridge_sample.fit(X_sample, y_sample)

    stability_results["Linear Regression"].append(
        get_hours_coefficient(linear_sample)
    )

    stability_results["Ridge alpha 30"].append(
        get_hours_coefficient(ridge_sample)
    )

stability_rows = []

for name, values in stability_results.items():
    stability_rows.append({
        "model": name,
        "hours_coefficient_mean": np.mean(values),
        "hours_coefficient_std": np.std(values, ddof=0)
    })

stability_df = pd.DataFrame(stability_rows)
stability_df.to_csv(
    OUTPUT_DIR / "coefficient_stability.csv",
    index=False
)

print("\nCOEFFICIENT STABILITY")
print(stability_df.to_string(index=False))

print("\nSPEND PREDICTION COMPLETED")
