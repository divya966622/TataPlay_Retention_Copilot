
import pandas as pd
import json

from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

import mock_llm
from llm_client import call_llm
from langchain_core.exceptions import OutputParserException

# Pydantic model for ticket extraction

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

# Test 1: Valid data with string urgency

record = TicketRecord(
    subscriber_id="TP02169",
    category="billing",
    urgency="3",
    wants_refund=True
)

print("Valid record:")
print(record)


# Test 2: Invalid urgency

try:
    TicketRecord(
        subscriber_id="TP02169",
        category="billing",
        urgency=9,
        wants_refund=True
    )
except ValidationError as error:
    print("\nInvalid urgency test:")
    print("Error type:", type(error).__name__)
    print("Field:", error.errors()[0]["loc"][0])


# Test 3: Invalid category

try:
    TicketRecord(
        subscriber_id="TP02169",
        category="refund",
        urgency=3,
        wants_refund=True
    )
except ValidationError as error:
    print("\nInvalid category test:")
    print("Error type:", type(error).__name__)
    print("Field:", error.errors()[0]["loc"][0])

# Create Pydantic output parser

parser = PydanticOutputParser(pydantic_object=TicketRecord)


# Create system and human prompts

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "TICKET EXTRACTOR\n"
        "Extract the ticket information into the required JSON format.\n"
        "{format_instructions}"
    ),
    ("human", "{ticket}")
])

prompt = prompt.partial(
    format_instructions=parser.get_format_instructions()
)


# Create LLM calling function

def run_llm(prompt_value):
    """Convert prompt messages and call the LLM."""

    messages = []

    for message in prompt_value.to_messages():

        if message.type == "system":
            role = "system"
        elif message.type == "human":
            role = "user"
        else:
            role = "assistant"

        messages.append({
            "role": role,
            "content": message.content
        })

    return call_llm(messages)


# Create extraction chain

extraction_chain = prompt | run_llm | parser

# Process all 150 tickets

tickets = pd.read_csv("data/raw/tickets.csv")

mock_llm.reset()

results = []

for _, row in tickets.iterrows():

    ticket_id = row["ticket_id"]
    ticket_text = row["text"]

    # Prepare messages
    prompt_messages = prompt.format_messages(ticket=ticket_text)

    messages = []

    for message in prompt_messages:
        role = "system" if message.type == "system" else "user"

        messages.append({
            "role": role,
            "content": message.content
        })

    record = None
    status = "manual_review"
    attempts = 0

    # First attempt + maximum 2 retries
    for attempt in range(3):

        attempts += 1

        response = call_llm(messages)

        try:
            record = parser.parse(response)

            status = "valid"
            break

        except OutputParserException as error:

            # Do not retry after the final attempt
            if attempt == 2:
                break

            messages.append({
                "role": "assistant",
                "content": response
            })

            messages.append({
                "role": "user",
                "content": f"VALIDATION ERROR: {error}"
            })

    # Store result
    results.append({
        "ticket_id": ticket_id,
        "status": status,
        "attempts": attempts,
        "record": record.model_dump() if record else None
    })


# Save results as JSON Lines
with open(
    "outputs/ticket_extractions.jsonl",
    "w",
    encoding="utf-8"
) as file:

    for result in results:
        file.write(json.dumps(result) + "\n")


# Print summary
results_df = pd.DataFrame(results)

print("\nTICKET EXTRACTION RESULTS")

print("Total tickets:", len(results_df))
print("Valid records:", (results_df["status"] == "valid").sum())
print("Manual review:", (results_df["status"] == "manual_review").sum())

print("\nAttempt counts:")
print(results_df["attempts"].value_counts().sort_index())

print("\nTotal mock API calls:", mock_llm._state["calls"])

print("\nResults saved to outputs/ticket_extractions.jsonl")
# Check extracted field values
valid_records = [
    result["record"]
    for result in results
    if result["record"] is not None
]

refund_count = sum(
    record["wants_refund"] for record in valid_records
)

missing_subscriber_count = sum(
    record["subscriber_id"] is None for record in valid_records
)

print("\nEXTRACTED FIELD SUMMARY")
print("Wants refund:", refund_count)
print("Missing subscriber ID:", missing_subscriber_count)