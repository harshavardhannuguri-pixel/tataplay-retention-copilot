import sys
from pathlib import Path

import pandas as pd

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import mock_llm

from llm_client import call_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

def call_model(prompt_value):
    """Convert LangChain messages into API messages and call the LLM."""
    messages = []

    for message in prompt_value.to_messages():
        role_map = {
            "system": "system",
            "human": "user",
            "ai": "assistant"
        }

        messages.append({
            "role": role_map[message.type],
            "content": message.content
        })

    return call_llm(messages)


def run_classifier(system_prompt, tickets):
    """Classify tickets and return the model responses."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ])

    chain = prompt | call_model | StrOutputParser()

    results = []

    for ticket in tickets:
        result = chain.invoke({"ticket": ticket})
        results.append(result.strip())

    return results


def main():
    """Run weak, zero-shot and few-shot ticket classification."""
    project_root = Path(__file__).resolve().parent.parent

    tickets_df = pd.read_csv(project_root / "data/raw/tickets.csv")
    examples_df = pd.read_csv(
        project_root / "data/raw/few_shot_examples.csv"
    )

    tickets_df["text"] = tickets_df["text"].fillna("").astype(str)
    readable = tickets_df[
        tickets_df["text"].str.strip() != "..."
    ].copy()

    print("Readable tickets:", len(readable))

    weak_prompt = "TICKET CLASSIFIER. Classify the ticket."

    strong_prompt = """
TICKET CLASSIFIER

You are a Tata Play customer support ticket classifier.
Classify the ticket into exactly one of these four labels:
billing, signal, plan_change, cancellation.

Respond with only the label.
Do not explain your answer.
Do not create any new labels.
""".strip()

    few_shot_prompt = strong_prompt + "\n\nExamples:\n"

    for _, example in examples_df.iterrows():
        few_shot_prompt += (
            f"Ticket: {example['text']}\n"
            f"Label: {example['label']}\n\n"
        )

    ticket_texts = readable["text"].tolist()
    true_labels = readable["true_category"].tolist()

    print("\nRunning weak prompt...")
    mock_llm.reset()
    weak_results = run_classifier(weak_prompt, ticket_texts)
    weak_valid = sum(
        result in mock_llm.LABELS for result in weak_results
    )
    weak_correct = sum(
        result == truth
        for result, truth in zip(weak_results, true_labels)
    )
    print("Weak valid labels:", weak_valid, "/", len(ticket_texts))
    print("Weak accuracy:", weak_correct / len(ticket_texts) * 100)

    print("\nRunning zero-shot prompt...")
    mock_llm.reset()
    zero_shot = run_classifier(strong_prompt, ticket_texts)
    zero_calls = mock_llm._state["calls"]
    zero_valid = sum(
        result in mock_llm.LABELS for result in zero_shot
    )
    zero_correct = sum(
        result == truth
        for result, truth in zip(zero_shot, true_labels)
    )
    print("Zero-shot valid labels:", zero_valid, "/", len(ticket_texts))
    print("Zero-shot correct:", zero_correct)
    print("Zero-shot accuracy:", zero_correct / len(ticket_texts) * 100)
    print("Zero-shot recovered rate limits:", zero_calls - len(ticket_texts))

    print("\nRunning few-shot prompt...")
    mock_llm.reset()
    few_shot = run_classifier(few_shot_prompt, ticket_texts)
    few_calls = mock_llm._state["calls"]
    few_valid = sum(
        result in mock_llm.LABELS for result in few_shot
    )
    few_correct = sum(
        result == truth
        for result, truth in zip(few_shot, true_labels)
    )
    print("Few-shot valid labels:", few_valid, "/", len(ticket_texts))
    print("Few-shot correct:", few_correct)
    print("Few-shot accuracy:", few_correct / len(ticket_texts) * 100)
    print("Few-shot recovered rate limits:", few_calls - len(ticket_texts))

    readable["zero_shot"] = zero_shot
    readable["few_shot"] = few_shot

    output = readable[
        ["ticket_id", "true_category", "zero_shot", "few_shot"]
    ]

    output_path = project_root / "outputs/ticket_classification.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)

    print("\nSaved:", output_path)

    wrong = readable[readable["few_shot"] != readable["true_category"]]
    print("\nFew-shot incorrect classifications:")
    print(wrong[["ticket_id", "text", "true_category", "few_shot"]].to_string(index=False))


if __name__ == "__main__":
    main()

