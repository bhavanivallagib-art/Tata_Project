# Tata Play Subscriber Retention & Support Copilot

## 1. Project Overview

The **Tata Play Subscriber Retention & Support Copilot** is a data-driven project that combines Data Analytics, Machine Learning, and Generative AI concepts to understand subscriber behaviour, predict customer churn, segment customers, analyze revenue, and assist customer support operations.

The project uses synthetic subscriber data to demonstrate how technology can help improve customer retention and customer support.

## 2. Project Objectives

- Analyze subscriber information and behaviour.
- Predict customer churn using Machine Learning models.
- Group subscribers into meaningful customer segments.
- Analyze subscriber revenue patterns.
- Classify customer support tickets using an LLM-based approach.
- Retrieve relevant customer support policies.
- Look up subscriber information and generate churn predictions.

## 3. Project Modules

### Part A: Data Foundation

- Generate synthetic subscriber data.
- Clean and prepare datasets.
- Store and manage data using SQLite.
- Perform data validation and auditing.

### Part B: Churn Prediction

- Train Logistic Regression and Random Forest models.
- Predict whether a subscriber is likely to stay or churn.
- Save trained models for future predictions.

### Part C: Customer Segmentation & Revenue Analysis

- Apply K-Means clustering to segment subscribers.
- Analyze customer groups and their characteristics.
- Perform revenue analysis.
- Generate visualizations.

### Part D: AI Support Copilot

- Integrate an LLM client with a mock LLM for offline testing.
- Classify customer support tickets.
- Compare zero-shot and few-shot classification.
- Retrieve relevant customer support policies.
- Search subscriber records using Subscriber ID.
- Display churn predictions using trained ML models.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| SQLAlchemy | Database operations |
| SQLite | Database |
| Joblib | Model saving and loading |
| Requests | API communication |
| Generative AI | Customer support assistance |

## 5. Project Structure

```text
Tata_Project/
│
├── data/
│   ├── raw/
│   ├── clean/
│   └── policies/
│
├── outputs/
│
├── SQL/
│
├── src/
│   ├── clean_data.py
│   ├── train_model.py
│   ├── predict_churn.py
│   ├── customer_segmentation.py
│   ├── revenue_analysis.py
│   ├── llm_client.py
│   ├── test_llm_client.py
│   ├── ticket_classifier.py
│   └── support_copilot.py
│
├── generate_data.py
├── mock_llm.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 6. Installation

### Step 1: Clone the repository

```bash
git clone https://github.com/bhavanivallagib-art/Tata_Project.git
```

### Step 2: Open the project folder

```bash
cd Tata_Project
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

## 7. How to Run the Project

Run the following commands from the project root directory.

### Part A: Data Foundation

```bash
py generate_data.py
py src/clean_data.py
```

### Part B: Churn Prediction

```bash
py src/train_model.py
py src/predict_churn.py
```

### Part C: Customer Segmentation & Revenue Analysis

```bash
py src/customer_segmentation.py
py src/revenue_analysis.py
```

### Part D: AI Support Copilot

Test the LLM client:

```bash
py src/test_llm_client.py
```

Run ticket classification:

```bash
py src/ticket_classifier.py
```

Run the customer support copilot:

```bash
py src/support_copilot.py
```

## 8. Ticket Classification Results

The ticket classification module evaluates zero-shot and few-shot classification approaches.

| Approach | Accuracy |
|---|---:|
| Zero-shot Classification | 84.25% |
| Few-shot Classification | 97.26% |

Few-shot classification achieved better accuracy on the evaluated ticket dataset of 146 readable tickets.

## 9. Customer Support Features

The Support Copilot provides:

- Customer question processing.
- Relevant policy identification.
- Subscriber information lookup.
- Logistic Regression churn prediction.
- Random Forest churn prediction.
- Offline LLM testing through a mock client.

## 10. Important Note

This project uses synthetic subscriber data for demonstration and learning purposes.

The current LLM integration uses a mock LLM client for offline testing. It does not require a real API key.

## 11. Future Enhancements

- Integrate a real LLM API securely.
- Develop an interactive customer support dashboard.
- Improve ticket classification with additional training examples.
- Add automated retention offer recommendations.
- Deploy the application as a web-based support system.

## 12. Conclusion

The Tata Play Subscriber Retention & Support Copilot demonstrates how Data Analytics, Machine Learning, and Generative AI can work together to support customer retention and customer service operations.

The project combines predictive analytics, customer segmentation, revenue analysis, ticket classification, policy retrieval, and subscriber-level churn prediction in one system.