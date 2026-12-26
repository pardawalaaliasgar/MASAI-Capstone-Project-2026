import json
from typing import Any


CONTRACT = {
    "reasoning": {"type": "string", "description": "One sentence"},
    "customer_name": {"type": ["string", "null"]},
    "product": {"type": ["string", "null"]},
    "issue_type": {
        "type": "string",
        "enum": ["billing", "technical", "cancellation", "other"],
    },
    "urgency": {"type": "string", "enum": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": ["number", "null"]},
}

_JSON_TYPES = {
    "string": lambda value: isinstance(value, str),
    "null": lambda value: value is None,
    "boolean": lambda value: isinstance(value, bool),
    "number": lambda value: isinstance(value, (int, float))
    and not isinstance(value, bool),
}


def clean_for_prompt(text: str) -> str:
    return " ".join(text.replace("!", "").split())


def build_prompt(text: str, feedback: str = "") -> str:
    sections = [
        "Write only valid JSON following this contract.",
        "CONTRACT:\n" + json.dumps(CONTRACT, indent=2),
    ]
    if feedback:
        sections.append(feedback)
    sections.append(f"MESSAGE: {clean_for_prompt(text)}")
    return "\n\n".join(sections)


def parse(raw: str) -> dict[str, Any]:
    if not isinstance(raw, str):
        raise ValueError("reply must be a string")

    def reject_non_json_constant(value: str) -> None:
        raise ValueError(f"invalid JSON constant: {value}")

    try:
        result = json.loads(raw, parse_constant=reject_non_json_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(result, dict):
        raise ValueError("reply must be a JSON object")
    return result


def check(result: Any) -> list[str]:
    if not isinstance(result, dict):
        return ["reply must be a JSON object"]

    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key {key!r}")
            continue

        value = result[key]
        accepted_types = rule["type"]
        if isinstance(accepted_types, str):
            accepted_types = [accepted_types]
        if not any(_JSON_TYPES[type_name](value) for type_name in accepted_types):
            expected = " or ".join(accepted_types)
            problems.append(f"{key!r} must be {expected}")
            continue

        allowed_values = rule.get("enum")
        if allowed_values is not None and value not in allowed_values:
            problems.append(
                f"{key!r} must be one of {', '.join(allowed_values)}"
            )

    extra_keys = sorted(set(result) - set(CONTRACT))
    if extra_keys:
        problems.append(f"unexpected keys: {', '.join(extra_keys)}")
    return problems
