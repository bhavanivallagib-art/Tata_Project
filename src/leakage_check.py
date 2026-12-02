
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from feature_engineering import build_features


# Load original cleaned data
df = pd.read_csv("data/clean/subscribers.csv")

# Build correct features without leakage
subscriber_ids, X, y = build_features()

# Add leakage columns only for comparison
X_leakage = X.copy()
X_leakage["closure_request_logged"] = (
    df["closure_request_logged"].values
)
X_leakage["next_cycle_recharge_inr"] = (
    df["next_cycle_recharge_inr"].values
)

# Same train / validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

XL_train, XL_val, _, _ = train_test_split(
    X_leakage, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


def evaluate(features_train, features_val, labels_train, labels_val):

    numeric = features_train.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical = features_train.select_dtypes(
        include=["object", "str"]
    ).columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    model.fit(features_train, labels_train)

    predictions = model.predict(features_val)

    return (
        accuracy_score(labels_val, predictions),
        f1_score(labels_val, predictions)
    )


# Correct model: leakage columns excluded
normal_accuracy, normal_f1 = evaluate(
    X_train, X_val, y_train, y_val
)

# Leakage model: leakage columns included
leak_accuracy, leak_f1 = evaluate(
    XL_train, XL_val, y_train, y_val
)

results = pd.DataFrame([
    {
        "experiment": "Without leakage",
        "accuracy": normal_accuracy,
        "f1": normal_f1
    },
    {
        "experiment": "With leakage",
        "accuracy": leak_accuracy,
        "f1": leak_f1
    }
])

print("\nLEAKAGE COMPARISON")
print(results.to_string(index=False))

results.to_csv(
    "outputs/leakage_comparison.csv",
    index=False
)

print("\nSaved outputs/leakage_comparison.csv")
