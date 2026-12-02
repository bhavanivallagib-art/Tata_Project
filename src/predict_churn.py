
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from feature_engineering import build_features

# Load churn model
churn_package = joblib.load(ROOT / "outputs" / "churn_model.joblib")
churn_model = churn_package["model"]

# Load spend prediction model
spend_model = joblib.load(
    ROOT / "outputs" / "spend_prediction_model.joblib"
)

# Build churn features and predict probabilities
subscriber_ids, X, y = build_features()
probabilities = churn_model.predict_proba(X)[:, 1]

results = pd.DataFrame({
    "subscriber_id": subscriber_ids,
    "churn_probability": probabilities,
    "churned": y
})

# Add segment names
segments = pd.read_csv(ROOT / "outputs" / "segments.csv")

results = results.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left"
)

# Select held-out test subscribers
test_scores = pd.read_csv(ROOT / "outputs" / "test_scores.csv")

test_results = results[
    results["subscriber_id"].isin(test_scores["subscriber_id"])
].copy()

# Prepare the seven spend prediction features
subscribers = pd.read_csv(
    ROOT / "data" / "clean" / "subscribers.csv"
)

spend_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "payment_mode",
    "auto_renew"
]

spend_input = subscribers[
    ["subscriber_id"] + spend_features
].copy()

# Predict spend using the trained regression model
spend_input["predicted_next_recharge_inr"] = (
    spend_model.predict(spend_input[spend_features])
)

# Merge predicted spend with churn scores
test_results = test_results.merge(
    spend_input[
        ["subscriber_id", "predicted_next_recharge_inr"]
    ],
    on="subscriber_id",
    how="left"
)

# Calculate expected revenue at risk
test_results["revenue_at_risk_inr"] = (
    test_results["churn_probability"]
    * test_results["predicted_next_recharge_inr"]
)

# Rank subscribers by revenue at risk
priority = test_results.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15)

priority = priority[[
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned"
]]

priority.to_csv(
    ROOT / "outputs" / "retention_priority.csv",
    index=False
)

print("\nTOP 15 RETENTION PRIORITY")
print(priority.to_string(index=False))

print(
    "\nTotal revenue at risk:",
    round(priority["revenue_at_risk_inr"].sum(), 2)
)

print(
    "Actual churners in top 15:",
    int(priority["churned"].sum())
)

print("\nSaved outputs/retention_priority.csv")
