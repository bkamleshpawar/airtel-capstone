"""Part A, Task 4: check records against a schema. It never fixes anything."""
import os

import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING = {"", "NA", "null", "None"}


def safe_int(value):
    """Return an int, or None if the value cannot be converted (never crashes)."""
    try:
        return int(str(value).strip())
    except (ValueError, TypeError):
        return None


def safe_float(value):
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return None


def validate_record(record, schema):
    """Return a list of (field, rule) pairs that this record breaks."""
    problems = []
    for field, rules in schema.items():
        value = record.get(field)

        # Rule 1: required. A missing value stops further checks on this field.
        if value is None or str(value).strip() in MISSING:
            if rules.get("required"):
                problems.append((field, "required"))
            continue

        # Rule 2: type. Convert numbers safely; failure means a "type" violation.
        if rules["type"] == "int":
            number = safe_int(value)
        elif rules["type"] == "float":
            number = safe_float(value)
        else:
            number = None
        if rules["type"] in ("int", "float") and number is None:
            problems.append((field, "type"))
            continue

        # Rules 3, 4, 5: min, max, allowed (in this order)
        if "min" in rules and number < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and number > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems


def count_violations(df, stage):
    """Run the validator on every row; return report rows for this stage."""
    counts = {}
    rows_with_violation = 0
    for record in df.to_dict("records"):
        problems = validate_record(record, SCHEMA)
        if problems:
            rows_with_violation += 1
        for pair in problems:
            counts[pair] = counts.get(pair, 0) + 1
    out = [[stage, f, r, n] for (f, r), n in sorted(counts.items())]
    out.append([stage, "ALL", "rows_with_any_violation", rows_with_violation])
    return out


def write_validation_report():
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    rows = count_violations(raw, "raw")
    if os.path.exists("data/clean/subscribers.csv"):
        clean = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
        rows += count_violations(clean, "clean")
    else:
        print("Clean file not found yet: only the raw stage was written.")
    report = pd.DataFrame(rows, columns=["stage", "field", "rule", "violations"])
    os.makedirs("outputs", exist_ok=True)
    report.to_csv("outputs/validation_report.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    write_validation_report()