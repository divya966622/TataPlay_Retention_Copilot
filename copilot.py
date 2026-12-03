import pandas as pd
import sqlite3
import joblib
import json

from features import build_features, get_model_features
from pydantic import BaseModel
from typing import Literal
import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from pathlib import Path
from llm_client import call_llm
class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str
    # Load subscriber and recharge data
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")

# Load churn model
churn_model = joblib.load("outputs/churn_model.joblib")

# Load retention priority list
priority = pd.read_csv("outputs/retention_priority.csv")

# Load subscriber segments
segments = pd.read_csv("outputs/segments.csv")

# Load policy evaluation settings
print("Subscribers:", len(subscribers))
print("Priority subscribers:", len(priority))
print("Segments:", len(segments))
print("Churn model loaded successfully")
# Connect to SQLite database
conn = sqlite3.connect("data/tataplay.db")

# Check available database tables
tables = pd.read_sql_query(
    "SELECT name FROM sqlite_master WHERE type='table'",
    conn
)

print("\nDatabase tables:")
print(tables)
# Get subscriber information from SQLite
subscriber_data = pd.read_sql_query(
    """
    SELECT subscriber_id, tenure_months
    FROM subscribers
    """,
    conn
)

print("\nSubscriber data:")
print(subscriber_data.head())
# Check recharge table columns
recharge_columns = pd.read_sql_query(
    "PRAGMA table_info(recharges)",
    conn
)

print("\nRecharge table columns:")
print(recharge_columns[["name", "type"]])
# Count failed recharges in the last 6 months
failed_data = pd.read_sql_query(
    """
    SELECT
        subscriber_id,
        COUNT(*) AS n_failed_6m
    FROM recharges
    WHERE status = 'failed'
      AND recharge_date >= '2025-09-30'
      AND recharge_date <= '2026-03-31'
    GROUP BY subscriber_id
    """,
    conn
)

print("\nFailed recharge counts:")
print(failed_data.head())
# Combine subscriber and failed recharge data
subscriber_data = subscriber_data.merge(
    failed_data,
    on="subscriber_id",
    how="left"
)

# Replace missing failed counts with zero
subscriber_data["n_failed_6m"] = (
    subscriber_data["n_failed_6m"].fillna(0).astype(int)
)

print("\nCombined subscriber data:")
print(subscriber_data.head())

print("\nSubscribers with zero failed recharges:",
      (subscriber_data["n_failed_6m"] == 0).sum())
# Build features using the shared function
feature_data = build_features(subscribers, recharges)

# Select the same model features used in Part B
X_all = get_model_features(feature_data)

# Predict churn probabilities
churn_probabilities = churn_model.predict_proba(X_all)[:, 1]

# Store predictions with subscriber IDs
predictions = pd.DataFrame({
    "subscriber_id": feature_data["subscriber_id"],
    "new_churn_probability": churn_probabilities
})

print("\nNew churn predictions:")
print(predictions.head())
# Compare new predictions with original Part B probabilities
priority_check = priority[
    ["subscriber_id", "churn_probability"]
].merge(
    predictions,
    on="subscriber_id",
    how="left"
)

# Compare after rounding to 4 decimal places
priority_check["matches"] = (
    priority_check["churn_probability"].round(4)
    ==
    priority_check["new_churn_probability"].round(4)
)

print("\nPrediction verification:")
print(priority_check.head())

print("\nMatching predictions:",
      priority_check["matches"].sum())

# Stop if predictions do not match
assert priority_check["matches"].all(), "Prediction mismatch!"

print("All 15 predictions match!")
def get_risk_band(probability):
    if probability >= 0.40:
        return "High"
    elif probability >= 0.20:
        return "Medium"
    else:
        return "Low"


priority_check["risk_band"] = (
    priority_check["churn_probability"].apply(get_risk_band)
)

print("\nRisk band counts:")
print(priority_check["risk_band"].value_counts())
# Add tenure and failed recharge information
priority_check = priority_check.merge(
    subscriber_data,
    on="subscriber_id",
    how="left"
)

# Add segment names
priority_check = priority_check.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left"
)

print("\nPriority subscriber details:")
print(priority_check[
    ["subscriber_id", "risk_band", "tenure_months",
     "n_failed_6m", "segment_name"]
])
def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks."""

    chunks = []
    start = 0

    while start + overlap < len(text):
        chunk = text[start:start + size]
        chunks.append(chunk)
        start += size - overlap

    return chunks
# Create ChromaDB client
client = chromadb.Client()

# Create embedding function
embedding_function = ONNXMiniLM_L6_V2()

# Create collection
collection = client.create_collection(
    name="tataplay_copilot",
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"}
)

print("\nCopilot ChromaDB collection created!")
# Load policy files
policy_folder = Path("data/policies")

documents = []
metadatas = []
ids = []

chunk_id = 0

for file_path in sorted(policy_folder.glob("*.txt")):

    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    chunks = chunk_text(text)

    for chunk in chunks:
        documents.append(chunk)

        metadatas.append({
            "source": file_path.name
        })

        ids.append(f"chunk_{chunk_id}")
        chunk_id += 1

# Store chunks in ChromaDB
collection.add(
    documents=documents,
    metadatas=metadatas,
    ids=ids
)

print("Total policy chunks stored:", len(documents))
def retrieve_policy(question):
    """Retrieve the top 3 relevant policy chunks."""

    results = collection.query(
        query_texts=[question],
        n_results=3
    )

    retrieved_chunks = []

    for document, metadata in zip(
        results["documents"][0],
        results["metadatas"][0]
    ):
        retrieved_chunks.append({
            "text": document,
            "source": metadata["source"]
        })

    return retrieved_chunks
test_results = retrieve_policy(
    "retention offer for a High risk subscriber with 13 months tenure and 3 failed recharges"
)

for item in test_results:
    print("\nSource:", item["source"])
    print(item["text"][:150])
    # Test LLM connection
test_response = call_llm([
    {
        "role": "system",
        "content": "RETENTION BRIEF. Return a JSON object only."
    },
    {
        "role": "user",
        "content": "Create a retention brief."
    }
])

print("\nLLM test response:")
print(test_response)
def get_recommended_action(risk_band, tenure_months, n_failed):
    """Select retention action based on business rules."""

    if risk_band == "High" and n_failed >= 3:
        return "Auto-renew setup call and grace extension"

    elif risk_band == "High" and tenure_months >= 12:
        return "Loyalty discount 15%"

    elif risk_band == "High":
        return "Free add-on pack for 2 months"

    else:
        return "No offer"
    print("\nTesting retention rules:")

print(get_recommended_action("High", 13, 3))
print(get_recommended_action("High", 20, 1))
print(get_recommended_action("High", 5, 1))
print(get_recommended_action("Medium", 34, 2))
def build_brief(subscriber_id):

    row = priority_check[
        priority_check["subscriber_id"] == subscriber_id
    ].iloc[0]

    risk_band = row["risk_band"]
    tenure_months = int(row["tenure_months"])
    n_failed = int(row["n_failed_6m"])
    segment = row["segment_name"]

    question = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure "
        f"and {n_failed} failed recharges"
    )

    policy_chunks = retrieve_policy(question)

    policy_context = ""

    for item in policy_chunks:
        policy_context += (
            f"\n[{item['source']}]\n{item['text']}\n"
        )

    messages = [
        {
            "role": "system",
            "content": (
                "RETENTION BRIEF. "
                "Return a JSON object only. "
                "Use only the provided policy context."
            )
        },
        {
            "role": "user",
            "content": (
                f"FACTS:\n"
                f"subscriber_id: {subscriber_id}\n"
                f"risk_band: {risk_band}\n"
                f"tenure_months: {tenure_months}\n"
                f"failed_recharges_6m: {n_failed}\n"
                f"segment: {segment}\n\n"
                f"POLICY CONTEXT:\n{policy_context}"
            )
        }
    ]

    for attempt in range(1, 4):

        response = call_llm(messages)

        print(f"\nAttempt {attempt}:")
        print(response)

        try:
            validated_brief = validate_brief(
                response,
                subscriber_id,
                risk_band,
                tenure_months,
                n_failed
            )

            print("\nValidated retention brief:")
            print(validated_brief.model_dump())

            return validated_brief

        except Exception as error:

            print("Validation failed:", error)

            messages.append({
                "role": "assistant",
                "content": response
            })

            messages.append({
                "role": "user",
                "content": (
                    f"VALIDATION ERROR: {error}. "
                    "Correct the JSON response. "
                    "Return a valid JSON object only."
                )
            })

    print("Manual review required:", subscriber_id)

    return None
def validate_brief(response, subscriber_id, risk_band,
                   tenure_months, n_failed):

    data = json.loads(response)

    brief = RetentionBrief.model_validate(data)

    if brief.subscriber_id != subscriber_id:
        raise ValueError("Subscriber ID mismatch")

    if brief.risk_band != risk_band:
        raise ValueError("Risk band mismatch")

    if brief.policy_source != "retention_offers_policy.txt":
        raise ValueError("Invalid policy source")

    expected_action = get_recommended_action(
        risk_band, tenure_months, n_failed
    )

    action = brief.recommended_action.lower()

    # Check whether the recommendation follows the correct rule
    if expected_action == "Auto-renew setup call and grace extension":
        valid = "auto-renew" in action and "grace extension" in action

    elif expected_action == "Loyalty discount 15%":
        valid = "loyalty" in action and "15" in action

    elif expected_action == "Free add-on pack for 2 months":
        valid = "add-on" in action and "2" in action

    else:
        valid = (
        "no retention offer" in action
        or "no offer" in action
    )

    if not valid:
        raise ValueError("Recommended action mismatch")

    # Save the standardized action
    brief.recommended_action = expected_action

    return brief
# Generate retention briefs for all 15 subscribers

output_records = []

for _, row in priority_check.iterrows():

    subscriber_id = row["subscriber_id"]

    print("\nProcessing:", subscriber_id)

    brief = build_brief(subscriber_id)

    if brief is not None:

        record = {
            "subscriber_id": subscriber_id,
            "status": "valid",
            "facts": {
                "risk_band": row["risk_band"],
                "tenure_months": int(row["tenure_months"]),
                "failed_recharges_6m": int(row["n_failed_6m"]),
                "segment": row["segment_name"]
            },
            "brief": brief.model_dump()
        }

    else:

        record = {
            "subscriber_id": subscriber_id,
            "status": "manual_review",
            "facts": {},
            "brief": None
        }

    output_records.append(record)


# Save results as JSONL
with open(
    "outputs/retention_briefs.jsonl",
    "w",
    encoding="utf-8"
) as file:

    for record in output_records:
        file.write(json.dumps(record) + "\n")


print("\nRETENTION BRIEF RESULTS")
print("Total subscribers:", len(output_records))

valid_count = sum(
    record["status"] == "valid"
    for record in output_records
)

print("Valid briefs:", valid_count)
print("Manual review:", len(output_records) - valid_count)
print("Results saved to outputs/retention_briefs.jsonl")