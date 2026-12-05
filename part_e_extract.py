"""Part E1 — Validated ticket extraction with feedback retry and measurement outputs."""

import json
import os
from typing import Any

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id: str, text: str, max_attempts: int) -> dict[str, Any]:
    feedback = ""
    last_reason = ""
    attempts_used = 0
    prompt_chars = 0
    parsed_obj: dict[str, Any] | None = None

    for attempt in range(1, max_attempts + 1):
        attempts_used = attempt
        prompt = build_prompt(text, feedback=feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            obj = parse(raw)
        except ValueError as exc:
            last_reason = "parse"
            feedback = (
                f"Your previous response was invalid: parse failure ({exc}). "
                "Return only a raw JSON object with no markdown fences."
            )
            continue

        problems = check(obj)
        if not problems:
            parsed_obj = obj
            last_reason = ""
            break

        last_reason = "validation"
        prob_str = ", ".join(f"{field}:{rule}" for field, rule in problems)
        feedback = (
            f"Your previous response was invalid: failed contract checks ({prob_str}). "
            "Fix all invalid fields and types."
        )

    if parsed_obj is not None:
        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempts_used,
            "failure_reason": "",
            "issue_type": parsed_obj["issue_type"],
            "urgency": parsed_obj["urgency"],
            "prompt_chars": prompt_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": attempts_used,
        "failure_reason": last_reason,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": prompt_chars,
    }


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300)

    raw_texts = tickets["text"].fillna("").astype(str).tolist()
    cleaned_texts = [clean_for_prompt(t) for t in raw_texts]

    chars_before = sum(len(t) for t in raw_texts)
    chars_after = sum(len(t) for t in cleaned_texts)
    reduction_pct = round(100.0 * (chars_before - chars_after) / chars_before, 2)

    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "chars_before": chars_before,
                "chars_after": chars_after,
                "reduction_pct": reduction_pct,
            },
            f,
            indent=2,
        )

    tradeoff_rows = []
    results_for_2: list[dict[str, Any]] = []

    for max_att in [1, 2, 3]:
        total_calls = 0
        total_prompt_chars = 0
        accepted_count = 0
        rejected_count = 0
        run_rows = []

        for tid, ctext in zip(tickets["ticket_id"].tolist(), cleaned_texts):
            rec = extract(tid, ctext, max_attempts=max_att)
            total_calls += rec["attempts"]
            total_prompt_chars += rec["prompt_chars"]
            if rec["status"] == "accepted":
                accepted_count += 1
            else:
                rejected_count += 1
            run_rows.append(
                {
                    "ticket_id": rec["ticket_id"],
                    "status": rec["status"],
                    "attempts": rec["attempts"],
                    "failure_reason": rec["failure_reason"],
                    "issue_type": rec["issue_type"],
                    "urgency": rec["urgency"],
                }
            )

        if max_att == 2:
            results_for_2 = run_rows

        tradeoff_rows.append(
            {
                "max_attempts": max_att,
                "accepted": accepted_count,
                "rejected": rejected_count,
                "mean_attempts": round(total_calls / len(cleaned_texts), 4),
                "prompt_chars": total_prompt_chars,
            }
        )

    pd.DataFrame(tradeoff_rows).to_csv("outputs/extraction_tradeoff.csv", index=False)
    pd.DataFrame(results_for_2).to_csv("outputs/extraction_results.csv", index=False)

    res_df = pd.DataFrame(results_for_2)
    merged = res_df[res_df["status"] == "accepted"].merge(
        tickets[["ticket_id", "category"]], on="ticket_id", how="left"
    )
    expected_issue = merged["category"].map(CATEGORY_TO_ISSUE)
    agreement = float((merged["issue_type"] == expected_issue).mean())

    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "accepted": int(len(merged)),
                "issue_type_agreement": round(agreement, 4),
            },
            f,
            indent=2,
        )

    print("Part E1 extraction complete.")


if __name__ == "__main__":
    main()