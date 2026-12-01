import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from pathlib import Path
print("All Customer Segmentation libraries imported successfully!")
df = pd.read_csv("data/clean/subscribers.csv")
print("\nCustomer dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
features = [
    "tenure_months",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "support_calls_90d",
    "channels_watched"
]
X = df[features]
print("\nSelected Features:")
print(X.head())
print("\nMissing values:")
print(X.isnull().sum())
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("\nFeatures Scaling completed successfully!")
print("Scaled data shape:", X_scaled.shape)
print("\nFirst 5 scaled rows:")
print(X_scaled[:5])
kemans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)
df["customer_segment"] = kemans.fit_predict(X_scaled)
print("\nK-Means Clustering completed successfully!")
print("\nCustomer segment Counts:")
print(df["customer_segment"].value_counts().sort_index())
segment_analysis = df.groupby("customer_segment")[features].mean()
print("\nCUSTOMER SEGMENTS ANALYSIS")
print(segment_analysis.round(2))
output_path = Path("outputs/customer_segments.csv")
df.to_csv(output_path, index=False)
print("\nCustomer segments saved successfully!")
print("File location:", output_path)