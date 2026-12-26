import json
from pathlib import Path
from typing import Any

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract


ROOT = Path(__file__).resolve().parent
TICKETS_PATH = ROOT / "data" / "clean" / "tickets.csv"
OUTPUT_DIR = ROOT / "outputs"
SAMPLE_SIZE = 300
CATEGORY_MAP = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id: str, text: str, max_attempts: int) -> dict[str, Any]:
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    total_prompt_chars = 0
    feedback = ""
    last_failure_reason = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        total_prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as exc:
            last_failure_reason = f"parse: {exc}"
        else:
            problems = check(result)
            if not problems:
                return {
                    "ticket_id": ticket_id,
                    "status": "accepted",
                    "attempts": attempt,
                    "failure_reason": "",
                    "issue_type": result["issue_type"],
                    "urgency": result["urgency"],
                    "result": result,
                    "prompt_chars": total_prompt_chars,
                }
            last_failure_reason = "validation: " + "; ".join(problems)

        feedback = (
            "Your previous response was invalid: " + last_failure_reason
        )

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure_reason,
        "issue_type": "",
        "urgency": "",
        "result": None,
        "prompt_chars": total_prompt_chars,
    }


def main() -> None:
    tickets = (
        pd.read_csv(TICKETS_PATH)
        .sort_values("ticket_id", kind="mergesort")
        .head(SAMPLE_SIZE)
        .copy()
    )
    tickets["clean_text"] = tickets["text"].map(clean_for_prompt)
    ticket_rows = tickets.to_dict("records")

    tradeoff_rows = []
    two_attempt_results = []
    for max_attempts in (1, 2, 3):
        results = [
            extract(
                row["ticket_id"],
                row["clean_text"],
                max_attempts=max_attempts,
            )
            for row in ticket_rows
        ]
        accepted = sum(result["status"] == "accepted" for result in results)
        tradeoff_rows.append(
            {
                "max_attempts": max_attempts,
                "accepted": accepted,
                "rejected": SAMPLE_SIZE - accepted,
                "mean_attempts": sum(result["attempts"] for result in results)
                / SAMPLE_SIZE,
                "prompt_chars": sum(
                    result["prompt_chars"] for result in results
                ),
            }
        )
        if max_attempts == 2:
            two_attempt_results = results

    chars_before = sum(len(text) for text in tickets["text"])
    chars_after = sum(len(text) for text in tickets["clean_text"])
    prompt_cleaning = {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": (
            100 * (chars_before - chars_after) / chars_before
            if chars_before
            else 0.0
        ),
    }

    accepted_results = [
        result for result in two_attempt_results if result["status"] == "accepted"
    ]
    agreements = [
        result["issue_type"] == CATEGORY_MAP[row["category"]]
        for row, result in zip(ticket_rows, two_attempt_results)
        if result["status"] == "accepted"
    ]
    extraction_quality = {
        "accepted": len(accepted_results),
        "issue_type_agreement": (
            sum(agreements) / len(agreements) if agreements else 0.0
        ),
    }

    OUTPUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame(
        tradeoff_rows,
        columns=[
            "max_attempts",
            "accepted",
            "rejected",
            "mean_attempts",
            "prompt_chars",
        ],
    ).to_csv(OUTPUT_DIR / "extraction_tradeoff.csv", index=False)
    pd.DataFrame(
        [
            {
                "ticket_id": result["ticket_id"],
                "status": result["status"],
                "attempts": result["attempts"],
                "failure_reason": result["failure_reason"],
                "issue_type": result["issue_type"],
                "urgency": result["urgency"],
            }
            for result in two_attempt_results
        ],
        columns=[
            "ticket_id",
            "status",
            "attempts",
            "failure_reason",
            "issue_type",
            "urgency",
        ],
    ).to_csv(OUTPUT_DIR / "extraction_results.csv", index=False)
    (OUTPUT_DIR / "prompt_cleaning.json").write_text(
        json.dumps(prompt_cleaning, indent=2) + "\n", encoding="utf-8"
    )
    (OUTPUT_DIR / "extraction_quality.json").write_text(
        json.dumps(extraction_quality, indent=2) + "\n", encoding="utf-8"
    )

    print(pd.DataFrame(tradeoff_rows).to_string(index=False))
    print(json.dumps(prompt_cleaning, indent=2))
    print(json.dumps(extraction_quality, indent=2))


if __name__ == "__main__":
    main()
