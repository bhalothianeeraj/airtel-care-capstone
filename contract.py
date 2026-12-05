"""Part E1 — Single extraction contract used both to format the prompt and validate JSON output."""

import json
import math
from typing import Any

EXTRACTION_CONTRACT: dict[str, dict[str, Any]] = {
    "reasoning": {
        "type": "str",
        "required": True,
        "description": "string (one sentence)",
    },
    "customer_name": {
        "type": "str_or_null",
        "required": True,
        "description": "string or null",
    },
    "product": {
        "type": "str_or_null",
        "required": True,
        "description": "string or null",
    },
    "issue_type": {
        "type": "enum",
        "required": True,
        "allowed": ["billing", "technical", "cancellation", "other"],
        "description": "one of billing, technical, cancellation, other",
    },
    "urgency": {
        "type": "enum",
        "required": True,
        "allowed": ["urgent", "normal", "low"],
        "description": "one of urgent, normal, low",
    },
    "refund_requested": {
        "type": "bool",
        "required": True,
        "description": "boolean",
    },
    "amount_inr": {
        "type": "num_or_null",
        "required": True,
        "description": "number or null (a boolean is not a number)",
    },
}


def clean_for_prompt(text: str) -> str:
    return " ".join(text.replace("!", "").split())


def build_prompt(text: str, feedback: str = "") -> str:
    contract_spec = json.dumps(
        {
            key: {k: v for k, v in spec.items() if k != "description"}
            for key, spec in EXTRACTION_CONTRACT.items()
        },
        indent=2,
    )
    lines = [
        "Write only valid JSON following this contract.",
        "CONTRACT:",
        contract_spec,
    ]
    if feedback:
        lines.append(feedback)
    lines.append(f"MESSAGE: {text}")
    return "\n".join(lines)


def parse(raw: str) -> dict[str, Any]:
    if not isinstance(raw, str):
        raise ValueError("Response is not a string")
    stripped = raw.strip()
    if stripped.startswith("```") or stripped.endswith("```"):
        raise ValueError("Markdown code fences are not valid raw JSON")
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Parsed JSON must be an object")
    return parsed


def _is_real_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return not (math.isnan(val) or math.isinf(val))


def check(result: dict[str, Any]) -> list[tuple[str, str]]:
    problems: list[tuple[str, str]] = []
    if not isinstance(result, dict):
        return [("root", "not_dict")]

    for key, spec in EXTRACTION_CONTRACT.items():
        if key not in result or result[key] is None and spec.get("required") and spec["type"] not in ("str_or_null", "num_or_null"):
            if key not in result:
                problems.append((key, "missing_key"))
                continue

        val = result[key]
        ftype = spec["type"]

        if ftype == "str":
            if not isinstance(val, str):
                problems.append((key, "type_str"))
        elif ftype == "str_or_null":
            if val is not None and not isinstance(val, str):
                problems.append((key, "type_str_or_null"))
        elif ftype == "enum":
            if not isinstance(val, str):
                problems.append((key, "type_enum"))
            elif val not in spec["allowed"]:
                problems.append((key, "not_in_allowed"))
        elif ftype == "bool":
            if not isinstance(val, bool):
                problems.append((key, "type_bool"))
        elif ftype == "num_or_null":
            if val is not None and not _is_real_number(val):
                problems.append((key, "type_num_or_null"))

    return problems