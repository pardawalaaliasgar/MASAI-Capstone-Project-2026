SCHEMA = {
 "subscriber_id": {"type": "str", "required": True},
 "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
 "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
 "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
 "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
 "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
 "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

import pandas as pd
import numpy as np
import os

def validate_record(record, schema):
    """
    Validates a record dict against a schema dict.
    Returns a list of (field, rule) tuples representing violations.
    Does NOT normalize or coerce values.
    """
    violations = []
    for field, rules in schema.items():
        val = record.get(field)

        # Check required
        is_val_missing = (val is None or str(val).strip() == "" or str(val).strip().lower() in ("na", "null", "none"))
        if rules.get("required", False):
            if is_val_missing:
                violations.append((field, "required"))
                continue

        if is_val_missing:
            continue # skip other rules for missing optional fields

        # Validate type
        expected_type = rules.get("type")
        typed_value = None
        if expected_type == "int":
            try:
                # To avoid issues with floats formatted as strings like "45.0"
                typed_value = int(float(str(val).strip()))
                if str(typed_value) != str(val).strip() and str(float(typed_value)) != str(val).strip():
                    # If it can't be cleanly matched to the exact string representation, it's a type violation
                    pass
            except ValueError:
                violations.append((field, "type"))
                continue
        elif expected_type == "float":
            try:
                typed_value = float(str(val).strip())
            except ValueError:
                violations.append((field, "type"))
                continue
        elif expected_type == "str":
            typed_value = str(val)

        # Validate allowed values
        if "allowed" in rules:
            if typed_value not in rules["allowed"]:
                violations.append((field, "allowed"))

        # Validate min
        if "min" in rules:
            if typed_value is None or typed_value < rules["min"]:
                violations.append((field, "min"))

        # Validate max
        if "max" in rules:
            if typed_value is None or typed_value > rules["max"]:
                violations.append((field, "max"))

    return violations

# Helper function to clean a single record (applying typical cleaning rules to see the difference)
def clean_record(raw_record):
    # We construct a clean record with string types
    cleaned = {}
    # subscriber_id
    cleaned["subscriber_id"] = str(raw_record.get("subscriber_id", "")).strip()

    # plan_id
    pid = str(raw_record.get("plan_id", "")).strip()
    if pid in ("", "NA", "null", "None", "P99"):
        pid = "P01" # Default/Fallback
    cleaned["plan_id"] = pid

    # contract
    c = str(raw_record.get("contract", "")).strip().lower().replace(" ", "-").replace("to-", "-to-")
    if "one" in c or "1" in c:
        c = "one-year"
    elif "two" in c or "2" in c:
        c = "two-year"
    else:
        c = "month-to-month"
    cleaned["contract"] = c

    # tenure_months
    t_raw = raw_record.get("tenure_months", "")
    try:
        t = int(float(str(t_raw).strip()))
        if t < 1 or t > 72:
            t = 12 # fallback default
    except ValueError:
        t = 12
    cleaned["tenure_months"] = str(t)

    # monthly_charges_inr
    mc_raw = raw_record.get("monthly_charges_inr", "")
    try:
        mc = float(str(mc_raw).strip())
        if mc <= 0 or mc > 3000:
            mc = 499.0 # fallback
    except ValueError:
        mc = 499.0
    cleaned["monthly_charges_inr"] = str(mc)

    # support_calls_30d
    sc_raw = raw_record.get("support_calls_30d", "")
    try:
        sc = int(float(str(sc_raw).strip()))
        if sc < 0 or sc > 20:
            sc = 0
    except ValueError:
        sc = 0
    cleaned["support_calls_30d"] = str(sc)

    # autopay
    ap = str(raw_record.get("autopay", "")).strip().capitalize()
    if ap not in ("Yes", "No"):
        ap = "No"
    cleaned["autopay"] = ap

    return cleaned

# Run validation on raw and clean stages
raw_subs = pd.read_csv('data/raw_subscribers.csv', dtype=str, keep_default_na=False).to_dict(orient='records')

raw_violation_rows = 0
clean_violation_rows = 0

# Dicts to accumulate specific field, rule counts
counts = {
    "raw": {},
    "clean": {}
}

for r in raw_subs:
    # Validate raw
    raw_v = validate_record(r, SCHEMA)
    if raw_v:
        raw_violation_rows += 1
        for f, rule in raw_v:
            counts["raw"][(f, rule)] = counts["raw"].get((f, rule), 0) + 1

    # Clean and validate
    cleaned_r = clean_record(r)
    clean_v = validate_record(cleaned_r, SCHEMA)
    if clean_v:
        clean_violation_rows += 1
        for f, rule in clean_v:
            counts["clean"][(f, rule)] = counts["clean"].get((f, rule), 0) + 1

# Compile report rows
report_rows = []

# Helper to dump counts into report
def add_stage_rows(stage, stage_counts, total_violating_rows):
    # Sort keys for consistent order
    for (field, rule) in sorted(stage_counts.keys()):
        report_rows.append({
            "stage": stage,
            "field": field,
            "rule": rule,
            "violations": stage_counts[(field, rule)]
        })
    # Add ALL row
    report_rows.append({
        "stage": stage,
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": total_violating_rows
    })

add_stage_rows("raw", counts["raw"], raw_violation_rows)
add_stage_rows("clean", counts["clean"], clean_violation_rows)

# Write report
os.makedirs('outputs', exist_ok=True)
validation_report_df = pd.DataFrame(report_rows)
validation_report_df.to_csv('outputs/validation_report.csv', index=False)

# Display the final summary
display(validation_report_df)
