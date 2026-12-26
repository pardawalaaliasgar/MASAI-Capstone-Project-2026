import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
TICKETS_PATH = ROOT / "data" / "clean" / "tickets.csv"
EXTRACTIONS_PATH = OUTPUT_DIR / "extraction_results.csv"
SCORES_PATH = OUTPUT_DIR / "churn_scores.csv"
FEATURES_PATH = OUTPUT_DIR / "subscriber_features.csv"
QUEUE_SIZE = 25
EXPECTED_ACCEPTED = 293
URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def queue_churn_rate(queue: pd.DataFrame) -> tuple[int, float]:
    subscribers = queue[["subscriber_id", "churned"]].drop_duplicates(
        "subscriber_id"
    )
    return len(subscribers), float(subscribers["churned"].mean())


def main() -> None:
    extractions = pd.read_csv(EXTRACTIONS_PATH)
    accepted = extractions.loc[extractions["status"] == "accepted"].copy()
    if len(accepted) != EXPECTED_ACCEPTED:
        raise ValueError(
            f"Expected {EXPECTED_ACCEPTED} accepted extractions, found {len(accepted)}"
        )

    ticket_data = pd.read_csv(TICKETS_PATH)[
        ["ticket_id", "subscriber_id", "created_at"]
    ]
    scores = pd.read_csv(SCORES_PATH)[
        ["subscriber_id", "risk_band", "churn_probability"]
    ]
    features = pd.read_csv(FEATURES_PATH)[["subscriber_id", "churned"]]
    enriched = accepted.merge(
        ticket_data, on="ticket_id", how="left", validate="one_to_one"
    ).merge(scores, on="subscriber_id", how="left", validate="many_to_one").merge(
        features, on="subscriber_id", how="left", validate="many_to_one"
    )
    if enriched[["subscriber_id", "created_at", "risk_band", "churned"]].isna().any().any():
        raise ValueError("Accepted tickets are missing ticket, risk-score, or churn data")

    enriched["created_at"] = pd.to_datetime(enriched["created_at"], errors="raise")
    enriched["urgency_order"] = enriched["urgency"].map(URGENCY_ORDER)
    enriched["risk_order"] = enriched["risk_band"].map(RISK_ORDER)
    if enriched[["urgency_order", "risk_order"]].isna().any().any():
        raise ValueError("Unexpected urgency or risk-band value in accepted extractions")

    urgency_only = enriched.sort_values(
        ["urgency_order", "created_at", "ticket_id"], kind="mergesort"
    ).head(QUEUE_SIZE)
    risk_aware = enriched.sort_values(
        ["urgency_order", "risk_order", "created_at", "ticket_id"],
        kind="mergesort",
    ).head(QUEUE_SIZE)
    output_columns = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability",
    ]
    risk_aware[output_columns].to_csv(
        OUTPUT_DIR / "priority_queue.csv", index=False
    )

    all_subscribers = features.drop_duplicates("subscriber_id")
    base_churn_rate = float(all_subscribers["churned"].mean())
    urgency_subscribers, urgency_churn_rate = queue_churn_rate(urgency_only)
    risk_subscribers, risk_churn_rate = queue_churn_rate(risk_aware)
    evaluation = {
        "base_churn_rate": base_churn_rate,
        "urgency_only_distinct_subscribers": urgency_subscribers,
        "urgency_only_churn_rate": urgency_churn_rate,
        "risk_aware_distinct_subscribers": risk_subscribers,
        "risk_aware_churn_rate": risk_churn_rate,
        "risk_aware_lift": risk_churn_rate / base_churn_rate,
        "urgency_only_low_band_tickets": int(
            (urgency_only["risk_band"] == "Low").sum()
        ),
    }
    (OUTPUT_DIR / "queue_evaluation.json").write_text(
        json.dumps(evaluation, indent=2) + "\n", encoding="utf-8"
    )

    print(risk_aware[output_columns].to_string(index=False))
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
