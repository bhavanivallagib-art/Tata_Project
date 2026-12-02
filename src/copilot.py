
import sys
import json
import re
from pathlib import Path

import pandas as pd
import joblib
from pydantic import BaseModel, ValidationError

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src"))

from feature_engineering import build_features
from llm_client import call_llm


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: str
    recommended_action: str
    policy_source: str


def load_policies():
    """Load policy documents from the data directory."""
    policy_dir = BASE_DIR / "data" / "policies"
    return {
        path.name: path.read_text(encoding="utf-8")
        for path in policy_dir.glob("*.txt")
    }


def retrieve_policies(question, policies, top_k=3):
    """Retrieve relevant policy documents using keyword overlap."""
    words = set(re.findall(r"\w+", question.lower()))

    scores = []
    for name, content in policies.items():
        content_words = set(re.findall(r"\w+", content.lower()))
        score = len(words.intersection(content_words))
        scores.append((score, name, content))

    scores.sort(reverse=True)

    selected = scores[:top_k]

    # Always include the retention policy.
    retention = policies.get("retention_offers_policy.txt")
    if retention:
        selected = [
            item for item in selected
            if item[1] != "retention_offers_policy.txt"
        ]
        selected.insert(
            0,
            (999, "retention_offers_policy.txt", retention)
        )

    return selected[:top_k]


def build_brief(subscriber_id):
    """Generate and validate one subscriber retention brief."""

    subscriber_id = str(subscriber_id).strip()

    subscribers = pd.read_csv(
        BASE_DIR / "data" / "clean" / "subscribers.csv"
    )

    subscriber = subscribers[
        subscribers["subscriber_id"].astype(str) == subscriber_id
    ]

    if subscriber.empty:
        raise ValueError(f"Subscriber not found: {subscriber_id}")

    # Load the latest churn model.
    package = joblib.load(
        BASE_DIR / "outputs" / "churn_model.joblib"
    )
    model = package["model"]
    threshold = package["threshold"]

    # Reuse the existing feature engineering pipeline.
    ids, X, y = build_features()

    id_list = [str(value) for value in ids]
    if subscriber_id not in id_list:
        raise ValueError("Subscriber missing from model features.")

    row_index = id_list.index(subscriber_id)
    features = X.iloc[[row_index]]

    probability = float(model.predict_proba(features)[0, 1])

    if probability >= 0.40:
        risk_band = "High"
    elif probability >= 0.20:
        risk_band = "Medium"
    else:
        risk_band = "Low"

    # Verify the model's test predictions against saved scores.
    test_scores = pd.read_csv(
        BASE_DIR / "outputs" / "test_scores.csv"
    )
    saved_score = test_scores[
        test_scores["subscriber_id"].astype(str) == subscriber_id
    ]

    if not saved_score.empty:
        expected = float(saved_score.iloc[0]["churn_probability"])
        assert round(probability, 4) == round(expected, 4), (
            f"Prediction mismatch for {subscriber_id}"
        )

    customer = subscriber.iloc[0]
    tenure = int(customer["tenure_months"])

    # Count failed recharges in the six-month data window.
    recharges = pd.read_csv(
        BASE_DIR / "data" / "clean" / "recharges.csv"
    )
    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    )

    latest_date = recharges["recharge_date"].max()
    cutoff = latest_date - pd.DateOffset(months=6)

    failed = recharges[
        (recharges["subscriber_id"].astype(str) == subscriber_id)
        & (recharges["status"].astype(str).str.lower() == "failed")
        & (recharges["recharge_date"] >= cutoff)
    ]

    failed_count = len(failed)

    # Read the existing segment assignment.
    segments = pd.read_csv(
        BASE_DIR / "outputs" / "segments.csv"
    )
    segment_row = segments[
        segments["subscriber_id"].astype(str) == subscriber_id
    ]

    segment = "Unknown"
    if not segment_row.empty:
        for column in ["segment", "segment_name", "cluster_name"]:
            if column in segment_row.columns:
                segment = str(segment_row.iloc[0][column])
                break

    policies = load_policies()

    question = (
        f"retention offer churn risk {risk_band} "
        f"tenure {tenure} failed recharges {failed_count}"
    )
    retrieved = retrieve_policies(question, policies)

    policy_context = "\n\n".join(
        f"[{name}]\n{content}"
        for _, name, content in retrieved
    )

    user_content = (
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure}\n"
        f"failed_recharges_6m: {failed_count}\n"
        f"segment: {segment}\n"
        f"churn_probability: {probability:.4f}\n"
        f"POLICY CONTEXT:\n{policy_context}"
    )

    messages = [
        {
            "role": "system",
            "content": (
                "RETENTION BRIEF. "
                "Use only the supplied policy context and subscriber facts. "
                "Return JSON only with these four fields: subscriber_id, "
                "risk_band, recommended_action, policy_source. "
                "Do not invent offers or policy rules."
            )
        },
        {
            "role": "user",
            "content": user_content
        }
    ]

    response = call_llm(messages, temperature=0.0, max_tokens=300)
    data = json.loads(response)

    brief = RetentionBrief(**data)

    # Consistency checks.
    assert brief.subscriber_id == subscriber_id
    assert brief.risk_band == risk_band


    if risk_band != "High":
        assert "No retention offer" in brief.recommended_action

    return brief.model_dump() if hasattr(brief, "model_dump") else brief.dict()


def main():
    """Generate retention briefs for the top 15 priority subscribers."""

    priority = pd.read_csv(
        BASE_DIR / "outputs" / "retention_priority.csv"
    )

    if "revenue_at_risk" in priority.columns:
        priority = priority.sort_values(
            "revenue_at_risk", ascending=False
        )

    top_subscribers = (
        priority["subscriber_id"].astype(str).head(15).tolist()
    )

    output_path = BASE_DIR / "outputs" / "retention_briefs.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = []

    for number, subscriber_id in enumerate(top_subscribers, start=1):
        print(f"Generating brief {number}/15: {subscriber_id}")

        brief = build_brief(subscriber_id)
        results.append(brief)

    with output_path.open("w", encoding="utf-8") as file:
        for brief in results:
            file.write(json.dumps(brief) + "\n")

    print("\nRETENTION BRIEFS COMPLETED")
    print("Briefs generated:", len(results))
    print("Saved:", output_path)

    print("\nRISK BAND SUMMARY")
    print(
        pd.Series([item["risk_band"] for item in results])
        .value_counts()
    )

    print("\nOFFER SUMMARY")
    print(
        pd.Series([item["recommended_action"] for item in results])
        .value_counts()
    )


if __name__ == "__main__":
    main()

