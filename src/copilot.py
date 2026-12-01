
import pandas as pd
import joblib
from pathlib import Path

print("Subscriber Support Copilot libraries imported successfully!")

BASE_DIR = Path(__file__).resolve().parent.parent



POLICY_DIR = BASE_DIR / "data" / "policies"

policies = {}

for file_path in POLICY_DIR.glob("*.txt"):
    policies[file_path.stem] = file_path.read_text(encoding="utf-8")

print("\nPolicy files loaded successfully!")

for policy_name in policies:
    print(policy_name)


def find_relevant_policy(question):

    question = question.lower()

    if any(word in question for word in [
        "cancel", "cancellation", "close", "closure", "disconnect"
    ]):
        return policies.get("cancellation_policy", "Policy not available.")

    elif any(word in question for word in [
        "plan", "upgrade", "downgrade", "pack"
    ]):
        return policies.get("plan_change_policy", "Policy not available.")

    elif any(word in question for word in [
        "recharge", "refund", "payment", "deducted", "charged"
    ]):
        return policies.get("recharge_and_refund_policy", "Policy not available.")

    elif any(word in question for word in [
        "offer", "discount", "retention"
    ]):
        return policies.get("retention_offers_policy", "Policy not available.")

    elif any(word in question for word in [
        "technical", "problem", "issue", "freezing",
        "frozen", "signal", "picture", "screen",
        "channels", "set top box", "not working"
    ]):
        return policies.get("technical_support_policy", "Policy not available.")

    else:
        return "No matching policy found."


SUBSCRIBER_FILE = BASE_DIR / "data" / "clean" / "subscribers.csv"

subscribers = pd.read_csv(SUBSCRIBER_FILE)

print("\nSubscriber dataset loaded successfully!")
print("Total subscribers:", len(subscribers))

MODEL_DIR = BASE_DIR / "outputs"

log_model = joblib.load(
    MODEL_DIR / "logistic_regression_model.pkl"
)

rf_model = joblib.load(
    MODEL_DIR / "random_forest_model.pkl"
)

print("\nBoth ML models loaded successfully!")

def get_subscriber_details(subscriber_id):

    subscriber_id = subscriber_id.strip().upper()

    subscriber = subscribers[
        subscribers["subscriber_id"].astype(str).str.upper()
        == subscriber_id
    ]

    if subscriber.empty:
        return None

    return subscriber.iloc[0]

print("\n================================")
print("CUSTOMER SUPPORT COPILOT")
print("================================")

customer_question = input("\nEnter customer question: ")

selected_policy = find_relevant_policy(customer_question)

print("\nSelected Policy:")
print(selected_policy)


print("\nSUBSCRIBER LOOKUP")

test_id = input("\nEnter Subscriber ID: ")

customer = get_subscriber_details(test_id)

if customer is not None:

    print("\nCustomer Details:")
    print(customer)

    customer_features = customer.drop(
        [
            "subscriber_id",
            "churned",
            "closure_request_logged",
            "next_cycle_recharge_inr"
        ]
    ).to_frame().T

    log_prediction = log_model.predict(customer_features)[0]

    rf_prediction = rf_model.predict(customer_features)[0]

    print("\nCHURN PREDICTION")

    print(
        "Logistic Regression:",
        "May Churn" if log_prediction == 1 else "Likely to Stay"
    )

    print(
        "Random Forest:",
        "May Churn" if rf_prediction == 1 else "Likely to Stay"
    )

else:
    print("\nSubscriber not found!")
