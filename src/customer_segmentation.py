
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.impute import SimpleImputer

# Load cleaned subscriber data
df = pd.read_csv("data/clean/subscribers.csv")
print("Dataset loaded:", df.shape)

# Required clustering features
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features].copy()

# Handle missing values and scale features
imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# Evaluate K from 2 to 8
print("\nK-MEANS EVALUATION")
results = []

for k in range(2, 9):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    labels = model.fit_predict(X_scaled)

    inertia = model.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "k": k,
        "inertia": inertia,
        "silhouette": silhouette
    })

    print(
        f"K={k} | Inertia={inertia:.2f} | "
        f"Silhouette={silhouette:.4f}"
    )

# Use K=4 for final segmentation
final_model = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

df["segment_id"] = final_model.fit_predict(X_scaled)

# Profile segments
profile = df.groupby("segment_id").agg(
    customers=("subscriber_id", "count"),
    avg_tenure=("tenure_months", "mean"),
    avg_hours=("hours_watched_per_week", "mean"),
    avg_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
)

print("\nSEGMENT PROFILES")
print(profile.round(2))

# Assign descriptive names
remaining = list(profile.index)
names = {}

at_risk = profile["churn_rate"].idxmax()
names[at_risk] = "At-Risk"
remaining.remove(at_risk)

premium = profile.loc[remaining, "avg_recharge"].idxmax()
names[premium] = "Premium"
remaining.remove(premium)

engaged = profile.loc[remaining, "avg_hours"].idxmax()
names[engaged] = "Engaged"
remaining.remove(engaged)

names[remaining[0]] = "Value"

df["segment_name"] = df["segment_id"].map(names)

# Save required output
Path("outputs").mkdir(exist_ok=True)

output = df[[
    "subscriber_id",
    "segment_id",
    "segment_name"
]]

output.to_csv("outputs/segments.csv", index=False)

pd.DataFrame(results).to_csv(
    "outputs/segmentation_evaluation.csv",
    index=False
)

print("\nSEGMENT COUNTS")
print(df["segment_name"].value_counts())

print("\nSaved outputs/segments.csv")
print("Saved outputs/segmentation_evaluation.csv")
