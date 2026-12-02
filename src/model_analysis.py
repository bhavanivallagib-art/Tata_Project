
import joblib
import pandas as pd
from pathlib import Path

from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from feature_engineering import build_features


# Load features
subscriber_ids, X, y = build_features()

# Same train / validation / test split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Load selected model
saved = joblib.load("outputs/churn_model.joblib")
model = saved["model"]

# Logistic Regression coefficients
classifier = model.named_steps["classifier"]
preprocessor = model.named_steps["preprocessor"]

feature_names = preprocessor.get_feature_names_out()
coefficients = classifier.coef_[0]

importance = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients,
    "absolute_importance": abs(coefficients)
})

importance = importance.sort_values(
    "absolute_importance",
    ascending=False
)

print("\nTOP 15 LOGISTIC REGRESSION FEATURES")
print(importance.head(15).to_string(index=False))

# Permutation importance on validation data
permutation = permutation_importance(
    model,
    X_val,
    y_val,
    scoring="f1",
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

permutation_df = pd.DataFrame({
    "feature": X_val.columns,
    "importance_mean": permutation.importances_mean,
    "importance_std": permutation.importances_std
}).sort_values("importance_mean", ascending=False)

print("\nVALIDATION PERMUTATION IMPORTANCE")
print(permutation_df.to_string(index=False))

# Save reports
Path("outputs").mkdir(exist_ok=True)

importance.to_csv(
    "outputs/logistic_feature_importance.csv",
    index=False
)

permutation_df.to_csv(
    "outputs/permutation_feature_importance.csv",
    index=False
)

print("\nFeature importance reports saved successfully!")
