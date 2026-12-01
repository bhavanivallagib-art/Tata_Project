
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

print("All Revenue Analysis libraries imported successfully!")

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "clean" / "recharges.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

# Create outputs folder if it does not exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load recharge dataset
df = pd.read_csv(DATA_PATH)

print("\nRecharge dataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

# ==========================================
# TOTAL REVENUE ANALYSIS
# ==========================================

successful_recharges = df[
    df["status"].str.strip().str.lower() == "success"
].copy()

total_revenue = successful_recharges["amount_inr"].sum()

print("\nREVENUE ANALYSIS")
print("Total Successful Recharges:", len(successful_recharges))
print("Total Successful Revenue: Rs.", total_revenue)

# ==========================================
# MONTHLY REVENUE ANALYSIS
# ==========================================

successful_recharges["recharge_date"] = pd.to_datetime(
    successful_recharges["recharge_date"],
    errors="coerce"
)

successful_recharges = successful_recharges.dropna(
    subset=["recharge_date"]
)

successful_recharges["month"] = (
    successful_recharges["recharge_date"].dt.to_period("M")
)

monthly_revenue = (
    successful_recharges
    .groupby("month")["amount_inr"]
    .sum()
)

print("\nMONTHLY REVENUE")
print(monthly_revenue)

monthly_revenue_df = monthly_revenue.reset_index()

monthly_revenue_df.to_csv(
    OUTPUT_DIR / "monthly_revenue.csv",
    index=False
)

print("\nMonthly Revenue Report saved successfully!")

# ==========================================
# CHANNEL-WISE REVENUE ANALYSIS
# ==========================================

channel_revenue = (
    successful_recharges
    .groupby("channel")["amount_inr"]
    .sum()
)

print("\nCHANNEL-WISE REVENUE")
print(channel_revenue)

channel_revenue_df = channel_revenue.reset_index()

channel_revenue_df.to_csv(
    OUTPUT_DIR / "channel_revenue.csv",
    index=False
)

print("\nChannel Revenue Report saved successfully!")

# ==========================================
# MONTHLY REVENUE GRAPH
# ==========================================

plt.figure(figsize=(10, 5))

plt.bar(
    monthly_revenue.index.astype(str),
    monthly_revenue.values
)

plt.title("Monthly Recharge Revenue")
plt.xlabel("Month")
plt.ylabel("Revenue (INR)")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "monthly_revenue.png"
)

plt.close()

print("\nMonthly Revenue Graph saved successfully!")

# ==========================================
# CHANNEL-WISE REVENUE GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.bar(
    channel_revenue.index.astype(str),
    channel_revenue.values
)

plt.title("Channel-wise Recharge Revenue")
plt.xlabel("Recharge Channel")
plt.ylabel("Revenue (INR)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "channel_revenue.png"
)

plt.close()

print("\nChannel Revenue Graph saved successfully!")

print("\n================================")
print("REVENUE ANALYSIS COMPLETED!")
print("================================")
