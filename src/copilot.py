
import sys
import json
import sqlite3
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from typing import Literal
from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_client import call_llm
from rag_system import PolicyRAG


MODEL_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]


class RetentionBrief(BaseModel):
    """Validate the retention recommendation returned by the model."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def build_brief(subscriber_id, priority, model, rag):
    """Build one subscriber's facts and generate a validated retention brief."""

    connection = sqlite3.connect(PROJECT_ROOT / "data/tataplay.db")

    query = """
    SELECT s.*,
           COALESCE(r.n_success_6m, 0) AS n_success_6m,
           COALESCE(r.n_failed_6m, 0) AS n_failed_6m,
           r.recency_days
    FROM subscribers s
    LEFT JOIN (
        SELECT subscriber_id,
               SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS n_success_6m,
               SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS n_failed_6m,
               CAST(
                   julianday('2026-03-31') -
                   julianday(MAX(CASE WHEN status = 'success'
                                      THEN recharge_date END))
                   AS INTEGER
               ) AS recency_days
        FROM recharges
        WHERE date(recharge_date) BETWEEN
              date('2026-03-31', '-6 months') AND date('2026-03-31')
        GROUP BY subscriber_id
    ) r ON s.subscriber_id = r.subscriber_id
    WHERE s.subscriber_id = ?
    """

    row = pd.read_sql_query(query, connection, params=(subscriber_id,))
    connection.close()

    if row.empty:
        raise ValueError(f"Subscriber not found: {subscriber_id}")

    row = row.replace({None: np.nan})

    # Re-score using the same Part B model and feature columns.
    features = row[MODEL_FEATURES]
    rescored_probability = float(model.predict_proba(features)[0][1])

    supplied_probability = float(priority["churn_probability"])
    assert round(rescored_probability, 4) == round(supplied_probability, 4), (
        f"Churn probability mismatch for {subscriber_id}: "
        f"{rescored_probability:.4f} vs {supplied_probability:.4f}"
    )

    if supplied_probability >= 0.40:
        risk_band = "High"
    elif supplied_probability >= 0.20:
        risk_band = "Medium"
    else:
        risk_band = "Low"

    tenure = int(row.iloc[0]["tenure_months"])
    failed = int(row.iloc[0]["n_failed_6m"])

    question = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure} months tenure and {failed} failed recharges"
    )

    retrieved = rag.retrieve(question, k=3)

    policy_context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in retrieved
    )

    allowed_sources = {item["source"] for item in retrieved}

    parser = PydanticOutputParser(pydantic_object=RetentionBrief)

    system_message = (
        "RETENTION BRIEF\n"
        "You are a Tata Play retention assistant. Recommend an action "
        "using only the supplied policy context. Do not invent policy rules. "
        "Return JSON only.\n"
        + parser.get_format_instructions()
    )

    user_message = (
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure}\n"
        f"failed_recharges_6m: {failed}\n"
        f"segment: {priority['segment_name']}\n\n"
        f"POLICY CONTEXT:\n{policy_context}"
    )

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message}
    ]

    reply = call_llm(messages)
    record = None
    error = None

    for attempt in range(3):
        try:
            record = parser.parse(reply)

            if record.subscriber_id != subscriber_id:
                raise ValueError("Subscriber ID does not match input.")

            if record.risk_band != risk_band:
                raise ValueError("Risk band does not match input.")

            if record.policy_source not in allowed_sources:
                raise ValueError("Policy source is not in retrieved context.")

            break

        except Exception as exc:
            error = str(exc)

            if attempt == 2:
                raise ValueError(
                    f"Could not validate brief for {subscriber_id}: {error}"
                ) from exc

            messages.append({"role": "assistant", "content": reply})
            messages.append({
                "role": "user",
                "content": f"VALIDATION ERROR: {error}"
            })
            reply = call_llm(messages)

    return {
        "subscriber_id": subscriber_id,
        "risk_band": risk_band,
        "tenure_months": tenure,
        "n_success_6m": int(row.iloc[0]["n_success_6m"]),
        "n_failed_6m": failed,
        "recency_days": (
            None if pd.isna(row.iloc[0]["recency_days"])
            else int(row.iloc[0]["recency_days"])
        ),
        "segment": priority["segment_name"],
        "churn_probability": supplied_probability,
        "brief": record.model_dump()
    }


def main():
    """Generate retention briefs for the 15 highest-risk subscribers."""

    priority_path = PROJECT_ROOT / "outputs/retention_priority.csv"
    output_path = PROJECT_ROOT / "outputs/retention_briefs.jsonl"

    priorities = pd.read_csv(priority_path).head(15)
    model = joblib.load(PROJECT_ROOT / "models/churn_model.pkl")

    rag = PolicyRAG()
    rag.build_index()

    results = []
    with output_path.open("w", encoding="utf-8") as file:
        for _, priority in priorities.iterrows():
            subscriber_id = str(priority["subscriber_id"])
            result = build_brief(subscriber_id, priority, model, rag)
            results.append(result)
            file.write(json.dumps(result) + "\n")
            print(
                subscriber_id,
                result["risk_band"],
                "->",
                result["brief"]["recommended_action"]
            )

    print("\nRetention Copilot results")
    print("Briefs generated:", len(results))
    print("Risk bands:")
    print(pd.Series([r["risk_band"] for r in results]).value_counts())
    print("\nRecommended actions:")
    print(pd.Series([
        r["brief"]["recommended_action"] for r in results
    ]).value_counts())
    print("Policy sources:")
    print(pd.Series([
        r["brief"]["policy_source"] for r in results
    ]).value_counts())
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
