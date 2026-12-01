
import sys
from pathlib import Path

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

sys.path.append(str(Path(__file__).resolve().parent.parent))

import mock_llm
import llm_client
from llm_client import call_llm


print("Ticket Classification libraries imported successfully!")

BASE_DIR = Path(__file__).resolve().parent.parent

TICKET_FILE = BASE_DIR / "data" / "raw" / "tickets.csv"
tickets = pd.read_csv(TICKET_FILE)

print("\nTickets dataset loaded successfully!")
print("Total tickets:", len(tickets))

tickets = tickets[
    tickets["text"].notna() &
    (tickets["text"] != "...")
].copy()

print("Readable tickets:", len(tickets))

def prompt_to_llm(prompt_value):
    messages = prompt_value.to_messages()

    formatted_messages = []

    for message in messages:
        if message.type == "system":
            role = "system"
        else:
            role = "user"

        formatted_messages.append({
            "role": role,
            "content": message.content
        })

    return call_llm(formatted_messages)

weak_prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET CLASSIFIER. Classify the ticket."),
    ("human", "{ticket_text}")
])

weak_chain = weak_prompt | prompt_to_llm | StrOutputParser()

mock_llm.reset()

test_ticket = tickets.iloc[0]["text"]

weak_result = weak_chain.invoke({
    "ticket_text": test_ticket
})

print("\nWEAK PROMPT TEST")
print("Ticket:", test_ticket)
print("Predicted Category:", weak_result)

strong_prompt = ChatPromptTemplate.from_messages([
    ("system", """
TICKET CLASSIFIER

You are a customer support ticket classification assistant.

Classify the given customer ticket into exactly one of these four categories:
- billing
- signal
- plan_change
- cancellation

Return only the label.
Do not provide any explanation.
Do not create new category labels.
"""),
    ("human", "{ticket_text}")
])

strong_chain = strong_prompt | prompt_to_llm | StrOutputParser()

mock_llm.reset()

strong_result = strong_chain.invoke({
    "ticket_text": test_ticket
})

print("\nSTRONG ZERO-SHOT TEST")
print("Ticket:", test_ticket)
print("Predicted Category:", strong_result)

zero_shot_results = []

mock_llm.reset()

for index, row in tickets.iterrows():

    result = strong_chain.invoke({
        "ticket_text": row["text"]
    })

    zero_shot_results.append(result)

print("\nZERO-SHOT CLASSIFICATION COMPLETED!")
print("Total tickets classified:", len(zero_shot_results))
print("\nFirst 10 predictions:")
print(zero_shot_results[:10])

EXAMPLE_FILE = BASE_DIR / "data" / "raw" / "few_shot_examples.csv"

examples = pd.read_csv(EXAMPLE_FILE)

print("\nFew-shot examples loaded successfully!")
print("Total examples:", len(examples))


few_shot_text = ""

for index, row in examples.iterrows():

    few_shot_text += (
        f"Ticket: {row['text']}\n"
        f"Label: {row['label']}\n\n"
    )


few_shot_prompt = ChatPromptTemplate.from_messages([
    ("system", """
TICKET CLASSIFIER

You are a customer support ticket classification assistant.

Classify the given customer ticket into exactly one of these four categories:
- billing
- signal
- plan_change
- cancellation

Here are some examples:

{examples}

Return only the label.
Do not provide any explanation.
Do not create new category labels.
"""),
    ("human", "{ticket_text}")
])

few_shot_chain = few_shot_prompt | prompt_to_llm | StrOutputParser()

mock_llm.reset()

few_shot_result = few_shot_chain.invoke({
    "examples": few_shot_text,
    "ticket_text": test_ticket
})

print("\nFEW-SHOT PROMPT TEST")
print("Ticket:", test_ticket)
print("Predicted Category:", few_shot_result)


few_shot_results = []

mock_llm.reset()

for index, row in tickets.iterrows():

    result = few_shot_chain.invoke({
        "examples": few_shot_text,
        "ticket_text": row["text"]
    })

    few_shot_results.append(result)

print("\nFEW-SHOT CLASSIFICATION COMPLETED!")
print("Total tickets classified:", len(few_shot_results))

print("\nFirst 10 Few-Shot Predictions:")
print(few_shot_results[:10])

true_labels = tickets["true_category"].tolist()

zero_shot_correct = sum(
    prediction == actual
    for prediction, actual in zip(zero_shot_results, true_labels)
)

few_shot_correct = sum(
    prediction == actual
    for prediction, actual in zip(few_shot_results, true_labels)
)

zero_shot_accuracy = round(
    zero_shot_correct / len(tickets) * 100, 2
)

few_shot_accuracy = round(
    few_shot_correct / len(tickets) * 100, 2
)

print("\nCLASSIFICATION ACCURACY")

print("Zero-Shot Correct:", zero_shot_correct, "/", len(tickets))
print("Few-Shot Correct:", few_shot_correct, "/", len(tickets))

print("Zero-Shot Accuracy:", zero_shot_accuracy, "%")
print("Few-Shot Accuracy:", few_shot_accuracy, "%")


results_df = pd.DataFrame({
    "ticket_id": tickets["ticket_id"].values,
    "true_category": tickets["true_category"].values,
    "zero_shot": zero_shot_results,
    "few_shot": few_shot_results
})

OUTPUT_FILE = BASE_DIR / "outputs" / "ticket_classification.csv"

results_df.to_csv(OUTPUT_FILE, index=False)

print("\nClassification results saved successfully!")
print("File:", OUTPUT_FILE)

results_df["is_correct"] = (
    results_df["true_category"] == results_df["few_shot"]
)

wrong_predictions = results_df[
    results_df["is_correct"] == False
]

print("\nWRONG FEW-SHOT PREDICTIONS")
print("Total wrong predictions:", len(wrong_predictions))

print(
    wrong_predictions[
        ["ticket_id", "true_category", "few_shot"]
    ]
)

wrong_details = wrong_predictions.merge(
    tickets[["ticket_id", "text"]],
    on="ticket_id",
    how="left"
)

print("\nFULL WRONG TICKET DETAILS")

print(
    wrong_details[
        ["ticket_id", "text", "true_category", "few_shot"]
    ].to_string(index=False)
)


print("\nERROR ANALYSIS SUMMARY")

print(
    "The four incorrect predictions mainly involve multiple customer intents "
    "and confusion between negative cancellation statements and actual cancellation requests."
)

print(
    "The prompt can be improved by adding explicit instructions to understand "
    "the full sentence, identify the primary intent, and carefully handle negation words."
)

print("\nCHAIN-OF-THOUGHT ANALYSIS")

print(
    "Chain-of-thought prompting is useful for complex tasks that require "
    "multi-step reasoning, but it may increase token usage and cost."
)

print(
    "It is not necessary for this ticket classification task because "
    "the model selects one of four fixed labels, and few-shot prompting "
    "already achieves 97.26% accuracy."
)

print("\nRATE LIMIT SUMMARY")

print(
    "Recovered Rate Limits:",
    llm_client.recovered_rate_limits
)
