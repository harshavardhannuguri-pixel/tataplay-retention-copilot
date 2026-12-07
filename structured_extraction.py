
import sys
import json
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import (
    StrOutputParser,
    PydanticOutputParser
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from llm_client import call_llm


class TicketRecord(BaseModel):
    """Validated structured information extracted from a support ticket."""

    subscriber_id: Optional[str] = None
    category: Literal[
        "billing", "signal", "plan_change", "cancellation", "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def call_model(prompt_value):
    """Convert LangChain messages and call the LLM client."""
    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = [
        {
            "role": role_map[msg.type],
            "content": msg.content
        }
        for msg in prompt_value.to_messages()
    ]

    return call_llm(messages)


def main():
    """Extract, validate and save structured records for all tickets."""

    input_path = PROJECT_ROOT / "data/raw/tickets.csv"
    output_path = PROJECT_ROOT / "outputs/ticket_extraction.jsonl"

    tickets = pd.read_csv(input_path).fillna("")
    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    system_prompt = """
TICKET EXTRACTOR

Extract the subscriber information, category, urgency and refund request
from the customer support ticket.

Use only these category values:
billing, signal, plan_change, cancellation, other.

Follow these output instructions:
{format_instructions}
""".strip()

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    raw_chain = prompt | call_model | StrOutputParser()
    structured_chain = raw_chain | parser

    output_path.parent.mkdir(parents=True, exist_ok=True)

    valid_first = 0
    valid_retry = 0
    manual_review = 0
    total_attempts = 0

    with output_path.open("w", encoding="utf-8") as output_file:

        for _, row in tickets.iterrows():
            ticket_id = str(row["ticket_id"])
            ticket_text = str(row["text"])

            prompt_value = prompt.invoke({"ticket": ticket_text})
            raw_reply = raw_chain.invoke({"ticket": ticket_text})
            total_attempts += 1

            record = None
            status = "manual_review"
            attempts = 1

            try:
                record = parser.parse(raw_reply)
                status = "valid"
                valid_first += 1

            except Exception as error:
                history = [
                    {
                        "role": (
                            "system" if msg.type == "system"
                            else "user" if msg.type == "human"
                            else "assistant"
                        ),
                        "content": msg.content
                    }
                    for msg in prompt_value.to_messages()
                ]

                for retry_number in range(2):
                    attempts += 1

                    history.append({
                        "role": "assistant",
                        "content": raw_reply
                    })
                    history.append({
                        "role": "user",
                        "content": f"VALIDATION ERROR: {error}"
                    })

                    raw_reply = call_llm(history)
                    total_attempts += 1

                    try:
                        record = parser.parse(raw_reply)
                        status = "valid"
                        valid_retry += 1
                        break

                    except Exception as retry_error:
                        error = retry_error

                if record is None:
                    manual_review += 1

            result = {
                "ticket_id": ticket_id,
                "status": status,
                "attempts": attempts,
                "record": (
                    json.loads(record.model_dump_json())
                    if record is not None else None
                )
            }

            output_file.write(json.dumps(result) + "\n")

    print("\nSTRUCTURED EXTRACTION RESULTS")
    print("Total tickets:", len(tickets))
    print("Valid on first attempt:", valid_first)
    print("Valid after retry:", valid_retry)
    print("Manual review:", manual_review)
    print("Total model attempts:", total_attempts)
    print("Saved output:", output_path)


if __name__ == "__main__":
    main()
