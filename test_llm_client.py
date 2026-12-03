
"""Basic tests for the LLM client."""

import mock_llm
from llm_client import call_llm


# Test 1: Simple LLM call
print("TEST 1: Simple LLM call")

mock_llm.reset()

messages = [
    {"role": "user", "content": "Hello"}
]

response = call_llm(messages)

print("LLM Response:")
print(response)


# Test 2: Check rate-limit recovery
print("\nTEST 2: Rate-limit recovery")

mock_llm.reset()

for i in range(30):
    response = call_llm([
        {"role": "user", "content": "Hello"}
    ])

print("Total API calls:", mock_llm._state["calls"])

# Test 3: Check max_tokens limit
print("\nTEST 3: Token limit")

mock_llm.reset()

response = call_llm(
    [{"role": "user", "content": "Explain artificial intelligence"}],
    max_tokens=3
)

print("Response:", response)


# Test 4: Check conversation memory
print("\nTEST 4: Conversation memory")

mock_llm.reset()

# Asking without previous conversation
messages = [
    {"role": "user", "content": "What is my name?"}
]

response = call_llm(messages)
print("Without previous conversation:", response)


# Asking with previous conversation
messages = [
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Nice to meet you, Asha."},
    {"role": "user", "content": "What is my name?"}
]

response = call_llm(messages)
print("With previous conversation:", response)

# Test 5: Check authentication and URL errors
print("\nTEST 5: Authentication and URL errors")

mock_llm.reset()

# Test missing Authorization header
response = mock_llm.post(
    mock_llm.URL,
    headers={"Content-Type": "application/json"},
    json={
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}]
    }
)

print("Missing Authorization status:", response.status_code)


# Test wrong URL
response = mock_llm.post(
    "https://wrong-url.com",
    headers={
        "Authorization": "Bearer offline-test-token",
        "Content-Type": "application/json"
    },
    json={
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}]
    }
)

print("Wrong URL status:", response.status_code)