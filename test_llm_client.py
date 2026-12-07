
import sys
from pathlib import Path

# Allow Python to find files in the project root
sys.path.append(str(Path(__file__).resolve().parent.parent))

import mock_llm
from llm_client import call_llm

messages = [
    {"role": "user", "content": "Say hello."}
]

# TEST 1: Successful request
print("\nTEST 1: Successful request")
mock_llm.reset()
print("Response:", call_llm(messages))

# TEST 2: Missing authorization
print("\nTEST 2: Missing authorization")
mock_llm.reset()

response = mock_llm.post(
    mock_llm.URL,
    headers={"Content-Type": "application/json"},
    json={"model": "openai/gpt-4o-mini", "messages": messages}
)
print("HTTP Status:", response.status_code)

# TEST 3: Wrong URL
print("\nTEST 3: Wrong URL")
mock_llm.reset()

response = mock_llm.post(
    "https://wrong-url.example.com",
    headers={"Authorization": "Bearer test-key"},
    json={"model": "openai/gpt-4o-mini", "messages": messages}
)
print("HTTP Status:", response.status_code)

# TEST 4: Token limit
print("\nTEST 4: Token limit")
mock_llm.reset()

reply = call_llm(
    [{"role": "user", "content": "Explain Tata Play in detail."}],
    max_tokens=3
)
print("Response:", reply)

# TEST 5: Conversation memory
print("\nTEST 5: Conversation memory")
mock_llm.reset()

print("Without previous conversation:")
print(call_llm([
    {"role": "user", "content": "What is my name?"}
]))

print("With previous conversation:")
print(call_llm([
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Nice to meet you, Asha."},
    {"role": "user", "content": "What is my name?"}
]))

# TEST 6: Rate-limit recovery
print("\nTEST 6: Rate-limit recovery")
mock_llm.reset()

for i in range(30):
    call_llm(messages)

total_calls = mock_llm._state["calls"]

print("Successful requests:", 30)
print("Total POST calls:", total_calls)
print("Recovered rate limits:", total_calls - 30)

assert total_calls == 33

print("\nAll demonstrations completed!")
