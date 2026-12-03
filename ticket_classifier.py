
"""Ticket classification using weak, zero-shot and few-shot prompts."""

import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import call_llm


# 1. Load data
tickets = pd.read_csv("data/raw/tickets.csv")
examples = pd.read_csv("data/raw/few_shot_examples.csv")

readable_tickets = tickets.dropna(
    subset=["text", "true_category"]
).copy()

readable_tickets = readable_tickets[
    (readable_tickets["text"].str.strip() != "")
    & (~readable_tickets["text"].str.contains(r"\.\.\.", na=False))
]

print("Readable tickets:", len(readable_tickets))


# 2. Function to call LLM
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


# 3. Weak prompt
weak_prompt = ChatPromptTemplate.from_messages([
    ("human", "TICKET CLASSIFIER. Classify the ticket:\n{ticket}")
])

weak_chain = weak_prompt | run_llm | StrOutputParser()


# 4. Strong zero-shot prompt
strong_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """TICKET CLASSIFIER

You are a support ticket classification assistant.

Classify the given ticket into exactly one of these four labels:
billing
signal
plan_change
cancellation

Return only the label.
Do not create new labels."""
    ),
    ("human", "{ticket}")
])

zero_shot_chain = strong_prompt | run_llm | StrOutputParser()


# 5. Few-shot prompt

# 5. Few-shot prompt

few_shot_text = ""

for _, example in examples.iterrows():
    few_shot_text += (
        f"Ticket: {example['text']}\n"
        f"Label: {example['label']}\n"
    )

few_shot_system = f"""TICKET CLASSIFIER

You are a support ticket classification assistant.

Classify the given ticket into exactly one of these four labels:
billing
signal
plan_change
cancellation

Return only the label.
Do not create new labels.

Here are the examples:

{few_shot_text}
"""

few_shot_prompt = ChatPromptTemplate.from_messages([
    ("system", few_shot_system),
    ("human", "{ticket}")
])

few_shot_chain = few_shot_prompt | run_llm | StrOutputParser()

# 6. Run three classifiers

# 6. Run three classifiers separately

results = []

# Weak classifier
mock_llm.reset()

for _, row in readable_tickets.iterrows():
    weak_result = weak_chain.invoke({"ticket": row["text"]})

    results.append({
        "ticket_id": row["ticket_id"],
        "true_category": row["true_category"],
        "weak": weak_result.strip()
    })

weak_calls = mock_llm._state["calls"]


# Zero-shot classifier
mock_llm.reset()

zero_results = []

for _, row in readable_tickets.iterrows():
    zero_result = zero_shot_chain.invoke({"ticket": row["text"]})
    zero_results.append(zero_result.strip())

zero_calls = mock_llm._state["calls"]


# Few-shot classifier
mock_llm.reset()

few_results = []

for _, row in readable_tickets.iterrows():
    few_result = few_shot_chain.invoke({"ticket": row["text"]})
    few_results.append(few_result.strip())

few_calls = mock_llm._state["calls"]


# Add zero-shot and few-shot results
results_df = pd.DataFrame(results)

results_df["zero_shot"] = zero_results
results_df["few_shot"] = few_results



# 7. Save results

# 7. Save results

results_df = pd.DataFrame(results)

results_df["zero_shot"] = zero_results
results_df["few_shot"] = few_results

results_df.to_csv(
    "outputs/ticket_classification.csv",
    index=False
)

print("\nClassification results saved.")


# 8. Calculate valid labels and accuracy

valid_labels = [
    "billing",
    "signal",
    "plan_change",
    "cancellation"
]

for column in ["weak", "zero_shot", "few_shot"]:

    valid_count = results_df[column].isin(valid_labels).sum()

    correct_count = (
        results_df[column] == results_df["true_category"]
    ).sum()

    accuracy = correct_count / len(results_df) * 100

    print("\n", column.upper())
    print("Valid labels:", valid_count)
    print("Correct predictions:", correct_count)
    print("Accuracy:", round(accuracy, 2), "%")


print("\nAPI CALL COUNTS")

print("Weak classifier:", weak_calls)
print("Zero-shot classifier:", zero_calls)
print("Few-shot classifier:", few_calls)

print("\nRecovered rate limits")
print("Weak:", weak_calls - 146)
print("Zero-shot:", zero_calls - 146)
print("Few-shot:", few_calls - 146)