
import sys
import json
from pathlib import Path
from typing import Optional, Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

# Project root path
BASE_DIR = Path(__file__).resolve().parent.parent

# Import root and src modules
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src"))

import mock_llm
import llm_client
from llm_client import call_llm


print("Ticket Extraction libraries imported successfully!")


# Pydantic schema
class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


# Extract and validate one ticket
def extract_ticket(ticket_text):

    messages = [
        {
            "role": "system",
            "content": """
TICKET EXTRACTOR

Extract the customer ticket details.

Return ONLY valid JSON.
Required fields:
- subscriber_id: string or null
- category: billing, signal, plan_change, cancellation, or other
- urgency: integer from 1 to 5
- wants_refund: true or false

Do not add explanations.
"""
        },
        {
            "role": "user",
            "content": ticket_text
        }
    ]

    for attempt in range(3):

        response = call_llm(messages)

        try:
            record = TicketRecord.model_validate_json(response)

            return record.model_dump(), "success"

        except (ValidationError, ValueError, json.JSONDecodeError) as error:

            if attempt == 2:
                return None, "manual_review"

            messages.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR: "
                    + str(error)
                    + ". Correct the JSON and return valid JSON only."
                )
            })

    return None, "manual_review"


# Main execution
def main():

    input_file = BASE_DIR / "data" / "raw" / "tickets.csv"

    output_file = (
        BASE_DIR / "outputs" / "ticket_extractions.jsonl"
    )

    # Load tickets
    tickets = pd.read_csv(input_file)

    print("\nTickets dataset loaded!")
    print("Original tickets:", len(tickets))

    # Remove unreadable tickets
    tickets = tickets[
        tickets["text"].notna()
        & (tickets["text"] != "...")
    ].copy()

    print("Readable tickets:", len(tickets))

    # Reset mock and retry counter
    mock_llm.reset()
    llm_client.recovered_rate_limits = 0

    results = []
    status_counts = {}

    # Process each ticket
    for index, row in tickets.iterrows():

        ticket_text = str(row["text"])

        record, status = extract_ticket(ticket_text)

        result = {
            "ticket_id": row["ticket_id"],
            "status": status,
            "extraction": record
        }

        results.append(result)

        status_counts[status] = (
            status_counts.get(status, 0) + 1
        )

        if (index + 1) % 25 == 0:
            print("Processed:", index + 1)

    # Create output directory
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save JSONL
    with output_file.open("w", encoding="utf-8") as file:

        for result in results:

            file.write(
                json.dumps(result, ensure_ascii=False)
                + "\n"
            )

    # Summary
    print("\nTICKET EXTRACTION COMPLETED")

    print("Total readable tickets:", len(tickets))

    print("\nStatus summary:")

    for status, count in status_counts.items():
        print(status, ":", count)

    print(
        "\nRecovered rate limits:",
        llm_client.recovered_rate_limits
    )

    print("\nOutput saved:", output_file)


if __name__ == "__main__":
    main()

