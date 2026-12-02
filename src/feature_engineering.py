
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

SUBSCRIBERS_PATH = BASE_DIR / "data" / "clean" / "subscribers.csv"
RECHARGES_PATH = BASE_DIR / "data" / "clean" / "recharges.csv"


def build_features():
    """
    Build subscriber features using cleaned subscriber
    and recharge data.

    Returns:
        subscriber_ids, X, y
    """

    subscribers = pd.read_csv(SUBSCRIBERS_PATH)
    recharges = pd.read_csv(RECHARGES_PATH)

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce"
    )

    # Recharge reference date
    reference_date = recharges["recharge_date"].max()

    # Successful recharge history
    successful = recharges[
        recharges["status"] == "success"
    ].copy()

    last_success = successful.groupby(
        "subscriber_id"
    )["recharge_date"].max()

    recency = (
        reference_date -
        subscribers["subscriber_id"].map(last_success)
    ).dt.days

    # Successful recharge counts
    success_count = successful.groupby(
        "subscriber_id"
    ).size()

    # Failed recharge counts
    failed_count = recharges[
        recharges["status"] == "failed"
    ].groupby("subscriber_id").size()

    subscribers["recency_days"] = recency

    subscribers["success_recharge_count"] = (
        subscribers["subscriber_id"]
        .map(success_count)
        .fillna(0)
    )

    subscribers["failed_recharge_count"] = (
        subscribers["subscriber_id"]
        .map(failed_count)
        .fillna(0)
    )

    # Exclude target, ID and leakage columns
    excluded = [
        "subscriber_id",
        "churned",
        "closure_request_logged",
        "next_cycle_recharge_inr"
    ]

    X = subscribers.drop(columns=excluded)
    y = subscribers["churned"].astype(int)

    return subscribers["subscriber_id"], X, y


if __name__ == "__main__":

    subscriber_ids, X, y = build_features()

    print("Feature engineering completed!")
    print("Feature shape:", X.shape)

    print("\nNumeric features:")
    print(X.select_dtypes(include="number").columns.tolist())

    print("\nCategorical features:")
    print(
        X.select_dtypes(include=["object", "str"])
        .columns.tolist()
    )

    print("\nMissing recency:", X["recency_days"].isna().sum())
    print("\nTarget distribution:")
    print(y.value_counts())

