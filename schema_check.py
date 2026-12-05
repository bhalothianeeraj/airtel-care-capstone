"""Part A, Task 4: Schema validation on raw and cleaned subscriber records."""
import csv
import os
from collections import Counter

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = {"", "NA", "null", "None"}


def safe_int(value):
    if isinstance(value, bool):
        return False, None
    try:
        return True, int(value)
    except (ValueError, TypeError):
        return False, None


def safe_float(value):
    if isinstance(value, bool):
        return False, None
    try:
        return True, float(value)
    except (ValueError, TypeError):
        return False, None


def validate_record(record, schema=SCHEMA):
    """Return list of (field, rule) violations without normalizing any value."""
    violations = []
    for field, rules in schema.items():
        raw_val = record.get(field, "")
        is_missing = raw_val is None or str(raw_val).strip() in MISSING_TOKENS

        if is_missing:
            if rules.get("required"):
                violations.append((field, "required"))
            continue

        expected_type = rules["type"]
        if expected_type == "int":
            ok, val = safe_int(raw_val)
        elif expected_type == "float":
            ok, val = safe_float(raw_val)
        else:
            ok, val = isinstance(raw_val, str), raw_val

        if not ok:
            violations.append((field, "type"))
            continue

        if "min" in rules and val < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and val > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and val not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def _validate_csv(path, stage):
    counts = Counter()
    rows_with_any = 0
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            errs = validate_record(row, SCHEMA)
            if errs:
                rows_with_any += 1
                counts.update(errs)

    report_rows = [
        {"stage": stage, "field": field, "rule": rule, "violations": count}
        for (field, rule), count in sorted(counts.items())
    ]
    report_rows.append(
        {"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any}
    )
    return report_rows


def write_validation_report(
    raw_path="data/raw_subscribers.csv",
    clean_path="data/clean/subscribers.csv",
    out_path="outputs/validation_report.csv",
):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rows = _validate_csv(raw_path, "raw") + _validate_csv(clean_path, "clean")
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["stage", "field", "rule", "violations"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    report = write_validation_report()
    for r in report:
        print(f"{r['stage']},{r['field']},{r['rule']},{r['violations']}")