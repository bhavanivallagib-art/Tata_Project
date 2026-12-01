# Tata Play Subscriber Retention & Support Copilot

## Overview

This project combines Data Analytics, Machine Learning, and Generative AI concepts to analyze Tata Play subscriber behaviour, predict churn, segment customers, analyze revenue, and support customer service operations.

The project uses synthetic data for demonstration.

## Reproduce

Clone the repository and install dependencies:

```bash
git clone -b main https://github.com/bhavanivallagib-art/Tata_Project.git
cd Tata_Project
pip install -r requirements.txt
```

Run the project from its root directory:

```bash
py generate_data.py
py src/clean_data.py
py src/train_model.py
py src/predict_churn.py
py src/customer_segmentation.py
py src/revenue_analysis.py
py src/test_llm_client.py
py src/ticket_classifier.py
py src/copilot.py
```

## Part A

### Data Foundation

- Subscribers: 2,415 raw rows; 2,400 after duplicate removal.
- Recharges: 13,055 raw rows; 12,985 after duplicate removal.
- Plans: 6 rows.
- Successful recharges: 11,442.
- Failed recharges: 1,422.
- Pending recharges: 121.
- Total successful recharge amount: ₹6,457,573.
- No invalid recharge amounts or dates remained after cleaning.

The project performs data cleaning, validation, auditing, and SQLite database creation.

## Part B

### Churn Prediction

Two classification models were trained and evaluated.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 82.50% | 78.33% |
| Precision | 64.62% | 49.55% |
| Recall | 40.78% | 53.40% |
| F1-score | 50.00% | 51.40% |
| ROC-AUC | 83.19% | 81.87% |

Logistic Regression achieved higher accuracy and ROC-AUC. Random Forest achieved higher recall and F1-score.

## Part C

### Customer Segmentation and Revenue Analysis

K-Means clustering was applied to 2,400 subscribers using 5 selected features and 4 clusters.

| Segment | Subscribers |
|---|---:|
| 0 | 456 |
| 1 | 648 |
| 2 | 798 |
| 3 | 498 |

Revenue analysis covered 11,442 successful recharges with a total value of ₹6,457,573.

Monthly revenue was analyzed from October 2025 to March 2026. Revenue was also grouped by recharge channel.

Generated outputs include customer segments, monthly revenue, channel revenue, and visualizations.

## Part D

### AI Support Copilot

The support copilot combines an offline mock LLM client, ticket classification, policy lookup, subscriber lookup, and churn predictions.

Ticket classification results on 146 readable tickets:

| Approach | Correct Predictions | Accuracy |
|---|---:|---:|
| Zero-shot | 123 | 84.25% |
| Few-shot | 142 | 97.26% |

The few-shot approach used 13 examples. Four few-shot predictions were incorrect.

The LLM client was tested successfully using the offline mock LLM. It includes rate-limit retry handling.

## Limitations and Next Steps

- The datasets are synthetic and do not represent actual Tata Play customer records.
- Ticket classification results are based on a limited set of 146 readable tickets and may not generalize to real-world tickets.
- Churn recall needs improvement, especially for identifying customers who may leave.
- The current LLM integration uses a mock client rather than a live LLM API.
- Future improvements include real LLM integration, more evaluation data, improved churn detection, and a customer support dashboard.
