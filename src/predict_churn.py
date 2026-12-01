import pandas as pd
import joblib
log_model = joblib.load("outputs/logistic_regression_model.pkl")
rf_model = joblib.load("outputs/random_forest_model.pkl")
print("Both ML models loaded successfully!")
df = pd.read_csv("data/clean/subscribers.csv")
X = df.drop(columns=[
    "subscriber_id",
    "churned",
    "closure_request_logged",
    "next_cycle_recharge_inr"
])
sample = X.iloc[[0]]
log_prediction = log_model.predict(sample)
rf_prediction = rf_model.predict(sample)
print("\nSUBSCRIBER CHURN PREDICTION")
print("Logistic Regression:", log_prediction[0])
print("Random Forest:", rf_prediction[0])
if rf_prediction[0] == 1:
    print("Result: Subscriber may churn.")
else:
    print("Result: Subscriber is likely to stay.")