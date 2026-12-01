
import pandas as pd
import sqlite3
from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

DB_PATH = BASE_DIR / "data" / "tataplay.db"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Project paths configured successfully!")

# ==========================================
# LOAD RAW DATA
# ==========================================

subscribers = pd.read_csv(DATA_DIR / "subscribers.csv")
recharges = pd.read_csv(DATA_DIR / "recharges.csv")
plans = pd.read_csv(DATA_DIR / "plans.csv")

print("\nRaw datasets loaded successfully!")
print("Subscribers:", subscribers.shape)
print("Recharges:", recharges.shape)
print("Plans:", plans.shape)

# ==========================================
# DATA AUDIT FUNCTION
# ==========================================

def audit_data(df, table_name):

    print("\n" + "=" * 50)
    print(f"DATA AUDIT: {table_name}")
    print("=" * 50)

    print("\nShape (Rows, Columns):")
    print(df.shape)

    print("\nColumn Data Types:")
    print(df.dtypes)

    print("\nMissing Values:")

    audit = pd.DataFrame({
        "Missing_Count": df.isna().sum(),
        "Missing_Percentage": (
            df.isna().mean() * 100
        ).round(2)
    })

    print(audit)

    print("\nExact Duplicate Rows:")
    print(df.duplicated().sum())


audit_data(subscribers, "Subscribers")
audit_data(recharges, "Recharges")
audit_data(plans, "Plans")

# ==========================================
# SUBSCRIBER DATA CLEANING
# ==========================================

subscribers_clean = subscribers.drop_duplicates().copy()

# Standardize city names

subscribers_clean["city"] = (
    subscribers_clean["city"]
    .str.strip()
    .str.lower()
    .replace({
        "bangalore": "bengaluru",
        "bombay": "mumbai",
        "madras": "chennai",
        "calcutta": "kolkata",
        "new delhi": "delhi",
        "hyd": "hyderabad"
    })
    .str.title()
)

# Standardize auto-renew values

subscribers_clean["auto_renew"] = (
    subscribers_clean["auto_renew"]
    .str.strip()
    .str.lower()
    .replace({
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    })
)

# Convert invalid ages to missing values

subscribers_clean.loc[
    (subscribers_clean["age"] < 10) |
    (subscribers_clean["age"] > 100),
    "age"
] = pd.NA

print("\nSUBSCRIBER CLEANING RESULTS")

print("Rows:", len(subscribers_clean))

print("\nCity counts:")
print(subscribers_clean["city"].value_counts())

print("\nAuto renew counts:")
print(subscribers_clean["auto_renew"].value_counts())

print("\nMissing values:")
print(subscribers_clean.isna().sum())

# ==========================================
# RECHARGE DATA CLEANING
# ==========================================

recharges_clean = recharges.drop_duplicates().copy()

# Keep only valid subscriber IDs

valid_subscriber_ids = set(
    subscribers_clean["subscriber_id"]
)

recharges_clean = recharges_clean[
    recharges_clean["subscriber_id"].isin(
        valid_subscriber_ids
    )
].copy()

# Standardize status

recharges_clean["status"] = (
    recharges_clean["status"]
    .str.strip()
    .str.lower()
)

# Convert recharge amount to numeric

recharges_clean["amount_inr"] = pd.to_numeric(
    recharges_clean["amount_inr"],
    errors="coerce"
)

# Replace invalid amounts using subscriber monthly recharge.
# This is an assumption for this synthetic dataset.

monthly_amounts = subscribers_clean.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

invalid_amounts = recharges_clean["amount_inr"].isna()

recharges_clean.loc[invalid_amounts, "amount_inr"] = (
    recharges_clean.loc[
        invalid_amounts, "subscriber_id"
    ].map(monthly_amounts)
)

# Parse recharge dates

recharges_clean["recharge_date"] = pd.to_datetime(
    recharges_clean["recharge_date"],
    errors="coerce"
)

print("\nRECHARGE CLEANING RESULTS")

print("Rows:", len(recharges_clean))

print("\nStatus counts:")
print(recharges_clean["status"].value_counts())

print("\nInvalid amounts remaining:")
print(recharges_clean["amount_inr"].isna().sum())

print("\nInvalid dates remaining:")
print(recharges_clean["recharge_date"].isna().sum())

print("\nTotal successful recharge amount:")

print(
    recharges_clean.loc[
        recharges_clean["status"] == "success",
        "amount_inr"
    ].sum()
)

# ==========================================
# SAVE CLEAN CSV FILES
# ==========================================

subscribers_clean.to_csv(
    CLEAN_DIR / "subscribers.csv",
    index=False
)

recharges_clean.to_csv(
    CLEAN_DIR / "recharges.csv",
    index=False
)

plans.to_csv(
    CLEAN_DIR / "plans.csv",
    index=False
)

print("\nClean CSV files saved successfully!")

# ==========================================
# CREATE SQLITE DATABASE
# ==========================================

with sqlite3.connect(DB_PATH) as connection:

    subscribers_clean.to_sql(
        "subscribers",
        connection,
        if_exists="replace",
        index=False
    )

    recharges_clean.to_sql(
        "recharges",
        connection,
        if_exists="replace",
        index=False
    )

    plans.to_sql(
        "plans",
        connection,
        if_exists="replace",
        index=False
    )

print("\nSQLite database created successfully!")

# ==========================================
# GENERATE DATA AUDIT REPORT
# ==========================================

audit_frames = []

for table_name, df in [
    ("Subscribers", subscribers),
    ("Recharges", recharges),
    ("Plans", plans)
]:

    table_audit = pd.DataFrame({
        "Table": table_name,
        "Column": df.columns,
        "Missing_Count": df.isna().sum().values,
        "Missing_Percentage": (
            df.isna().mean() * 100
        ).round(2).values,
        "Duplicate_Rows": [
            df.duplicated().sum()
        ] * len(df.columns)
    })

    audit_frames.append(table_audit)

audit_report = pd.concat(
    audit_frames,
    ignore_index=True
)

audit_report.to_csv(
    OUTPUT_DIR / "data_audit_report.csv",
    index=False
)

print("\nData audit report saved successfully!")

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 50)
print("DATA CLEANING COMPLETED SUCCESSFULLY!")
print("=" * 50)

print("Clean subscribers:", len(subscribers_clean))
print("Clean recharges:", len(recharges_clean))
print("Plans:", len(plans))

print("\nGenerated files:")
print(CLEAN_DIR)
print(DB_PATH)
print(OUTPUT_DIR / "data_audit_report.csv")
