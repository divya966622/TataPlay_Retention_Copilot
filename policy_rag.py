
import pandas as pd
from pathlib import Path
import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from llm_client import call_llm
SIMILARITY_THRESHOLD = 0.32
def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks."""

    chunks = []
    start = 0

    while start + overlap < len(text):
        chunk = text[start:start + size]
        chunks.append(chunk)
        start += size - overlap

    return chunks
def chunk_text_small(text):
    """Split text into smaller overlapping chunks."""
    return chunk_text(text, size=200, overlap=30)
from pathlib import Path

policy_folder = Path("data/policies")

total_chunks = 0

for file_path in sorted(policy_folder.glob("*.txt")):

    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    chunks = chunk_text(text)

    print(file_path.name, ":", len(chunks), "chunks")

    total_chunks += len(chunks)

print("\nTotal chunks:", total_chunks)
# Create an in-memory ChromaDB client
client = chromadb.Client()

# Create embedding function
embedding_function = ONNXMiniLM_L6_V2()

# Create collection
collection = client.create_collection(
    name="tataplay_policies",
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"}
)

print("ChromaDB collection created successfully!")
# Store policy chunks in ChromaDB

chunk_ids = []
chunk_texts = []
metadatas = []

for file_path in sorted(policy_folder.glob("*.txt")):

    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    chunks = chunk_text(text)

    for index, chunk in enumerate(chunks):

        chunk_id = f"{file_path.stem}_{index}"

        chunk_ids.append(chunk_id)
        chunk_texts.append(chunk)

        metadatas.append({
            "source": file_path.name,
            "chunk": index
        })

collection.add(
    ids=chunk_ids,
    documents=chunk_texts,
    metadatas=metadatas
)

print("Total stored chunks:", collection.count())
def retrieve(query, k=3):
    """Retrieve the most relevant policy chunks."""

    results = collection.query(
        query_texts=[query],
        n_results=k
    )

    retrieved_chunks = []

    for i in range(len(results["documents"][0])):

        distance = results["distances"][0][i]
        similarity = 1 - distance

        retrieved_chunks.append({
            "source": results["metadatas"][0][i]["source"],
            "similarity": similarity,
            "text": results["documents"][0][i]
        })

    return retrieved_chunks
# Test retrieval

query = "How can I get a refund for my recharge?"

results = retrieve(query)

for result in results:
    print("\nSource:", result["source"])
    print("Similarity:", round(result["similarity"], 3))
    print("Text:", result["text"][:150])
    # Evaluate policy retrieval


# Evaluate policy retrieval


# Evaluate retrieval similarity

eval_df = pd.read_csv("data/raw/policy_eval.csv")

top1_correct = 0
top3_correct = 0

answerable_count = 0
unanswerable_count = 0

answerable_similarities = []
unanswerable_similarities = []

for _, row in eval_df.iterrows():

    results = retrieve(row["question"], k=3)

    top1_source = results[0]["source"]
    top1_similarity = results[0]["similarity"]

    top3_sources = [
        result["source"] for result in results
    ]

    # Unanswerable questions
    if pd.isna(row["expected_file"]):

        unanswerable_count += 1
        unanswerable_similarities.append(top1_similarity)

        continue

    # Answerable questions
    answerable_count += 1
    answerable_similarities.append(top1_similarity)

    if top1_source == row["expected_file"]:
        top1_correct += 1

    if row["expected_file"] in top3_sources:
        top3_correct += 1


print("\nRETRIEVAL EVALUATION")
def answer(question):
    """Answer a policy question using retrieved policy context."""

    # Step 1: Retrieve top 3 policy chunks
    results = retrieve(question, k=3)

    # Step 2: Get the best similarity score
    best_similarity = results[0]["similarity"]

    print("Best similarity:", round(best_similarity, 3))
    print("Retrieved policy:", results[0]["source"])

    # Step 3: Reject questions with low similarity
    if best_similarity < SIMILARITY_THRESHOLD:
        return "I don't have enough information to answer that."

    # Step 4: Prepare policy context
    context = ""

    for result in results:
        context += (
            f'[{result["source"]}]\n'
            f'{result["text"]}\n\n'
        )

    # Step 5: Create LLM messages
    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. "
                "Answer using only the provided policy context. "
                "If the answer is not in the context, "
                "say you do not have enough information."
            )
        },
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{context}"
                f"QUESTION:\n{question}"
            )
        }
    ]

    # Step 6: Print messages for checking
    print("\nSYSTEM MESSAGE:")
    print(messages[0]["content"])

    print("\nUSER MESSAGE:")
    print(messages[1]["content"])
    print("\nRETRIEVED CONTEXT:")
    print(context)

    # Step 7: Call the LLM
    response = call_llm(messages)
    print("\nRETRIEVED CONTEXT:")
    print(context)

    return response
# Test answerable question
question1 = "My top-up money was deducted but the recharge did not go through. When will I get it back?"
print("\nANSWERABLE QUESTION")
print("Question:", question1)
print("Answer:", answer(question1))


# Test unanswerable question
question2 = "Can I get a free television with my subscription?"

print("\nUNANSWERABLE QUESTION")
print("Question:", question2)
print("Answer:", answer(question2))
def answer_ungrounded(question):
    """Answer a question without policy context."""

    messages = [
        {
            "role": "system",
            "content": "POLICY ASSISTANT. Answer the question."
        },
        {
            "role": "user",
            "content": question
        }
    ]

    return call_llm(messages)


# Load evaluation questions
eval_df = pd.read_csv("data/raw/policy_eval.csv")

results_list = []

for _, row in eval_df.iterrows():

    question = row["question"]
    expected_file = row["expected_file"]

    # Retrieve top 3 policy chunks
    retrieved = retrieve(question, k=3)

    top1_source = retrieved[0]["source"]
    top1_similarity = retrieved[0]["similarity"]

    # Check whether expected file is in top 3
    if pd.notna(expected_file):
        hit_at_3 = expected_file in [
            item["source"] for item in retrieved
        ]
    else:
        hit_at_3 = None

    # Grounded answer: uses policy context and threshold
    grounded = answer(question)

    # Ungrounded answer: no policy context
    ungrounded = answer_ungrounded(question)

    results_list.append({
        "question": question,
        "expected_file": expected_file,
        "top1_source": top1_source,
        "top1_similarity": round(top1_similarity, 3),
        "hit_at_3": hit_at_3,
        "grounded_answer": grounded,
        "ungrounded_answer": ungrounded
    })


# Save evaluation results
results_df = pd.DataFrame(results_list)

results_df.to_csv("outputs/rag_eval.csv", index=False)

print("\nRAG EVALUATION COMPLETED")
print("Total questions:", len(results_df))
print("Results saved to outputs/rag_eval.csv")
# Test smaller chunk size
# Test smaller chunk size
small_chunks = []

policy_folder = Path("data/policies")

for file_path in sorted(policy_folder.glob("*.txt")):
    text = file_path.read_text(encoding="utf-8")
    small_chunks.extend(chunk_text_small(text))

print("\nSMALL CHUNK EXPERIMENT")
print("Total chunks:", len(small_chunks))
# Evaluate smaller chunks
small_client = chromadb.Client()

small_collection = small_client.create_collection(
    name="small_policy_test",
    embedding_function=ONNXMiniLM_L6_V2(),
    metadata={"hnsw:space": "cosine"}
)

small_collection.add(
    documents=small_chunks,
    ids=[f"small_{i}" for i in range(len(small_chunks))]
)

print("\nSMALL CHUNK RETRIEVAL TEST")

answerable_questions = eval_df[
    eval_df["expected_file"].notna()
]

correct = 0

for _, row in answerable_questions.iterrows():

    result = small_collection.query(
        query_texts=[row["question"]],
        n_results=3
    )

    retrieved_text = " ".join(result["documents"][0])

    if row["expected_fact"].lower() in retrieved_text.lower():
        correct += 1

print("Correct facts in top 3:", correct)
print("Total answerable questions:", len(answerable_questions))
small_correct_answers = 0

for _, row in answerable_questions.iterrows():

    result = small_collection.query(
        query_texts=[row["question"]],
        n_results=3
    )

    context = "\n".join(result["documents"][0])

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. "
                "Answer using only the provided context. "
                "If the answer is not present, say you do not have enough information."
            )
        },
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{context}\n"
                f"QUESTION:\n{row['question']}"
            )
        }
    ]

    response = call_llm(messages)

    if row["expected_fact"].lower() in response.lower():
        small_correct_answers += 1

print(
    "Correct grounded answers:",
    small_correct_answers,
    "out of",
    len(answerable_questions)
)