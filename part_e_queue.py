"""Part E5 — Build urgency-only and risk-aware priority queues and evaluate churn lift."""

import json
import os

import pandas as pd

URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
RISK_RANK = {"High": 0, "Medium": 1, "Low": 2}


def main() -> None:
    os.makedirs("outputs", exist_ok=True)

    ext_df = pd.read_csv("outputs/extraction_results.csv", keep_default_na=False)
    accepted = ext_df[ext_df["status"] == "accepted"].copy()

    tickets_df = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)[
        ["ticket_id", "created_at"]
    ]
    scores_df = pd.read_csv("outputs/churn_scores.csv", keep_default_na=False)[
        ["subscriber_id", "churn_probability", "risk_band"]
    ]
    features_df = pd.read_csv("outputs/subscriber_features.csv", keep_default_na=False)[
        ["subscriber_id", "churned"]
    ]
    features_df["churned"] = features_df["churned"].astype(int)

    merged = (
        accepted.merge(tickets_df, on="ticket_id", how="left")
        .merge(scores_df, on="subscriber_id", how="left")
        .merge(features_df, on="subscriber_id", how="left")
    )

    merged["_urg_ord"] = merged["urgency"].map(URGENCY_RANK)
    merged["_risk_ord"] = merged["risk_band"].map(RISK_RANK)

    urgency_only = merged.sort_values(
        ["_urg_ord", "created_at", "ticket_id"],
        ascending=[True, True, True],
        kind="mergesort",
    ).head(25)

    risk_aware = merged.sort_values(
        ["_urg_ord", "_risk_ord", "created_at", "ticket_id"],
        ascending=[True, True, True, True],
        kind="mergesort",
    ).head(25)

    risk_aware[
        [
            "ticket_id",
            "subscriber_id",
            "urgency",
            "issue_type",
            "risk_band",
            "churn_probability",
        ]
    ].to_csv("outputs/priority_queue.csv", index=False)

    base_churn_rate = float(features_df["churned"].mean())

    uo_subs = urgency_only.drop_duplicates(subset=["subscriber_id"])
    uo_distinct = int(len(uo_subs))
    uo_churn_rate = float(uo_subs["churned"].mean())
    uo_low_band_tickets = int((urgency_only["risk_band"] == "Low").sum())

    ra_subs = risk_aware.drop_duplicates(subset=["subscriber_id"])
    ra_distinct = int(len(ra_subs))
    ra_churn_rate = float(ra_subs["churned"].mean())
    ra_lift = float(ra_churn_rate / base_churn_rate)

    eval_out = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": uo_distinct,
        "urgency_only_churn_rate": round(uo_churn_rate, 4),
        "risk_aware_distinct_subscribers": ra_distinct,
        "risk_aware_churn_rate": round(ra_churn_rate, 4),
        "risk_aware_lift": round(ra_lift, 2),
        "urgency_only_low_band_tickets": uo_low_band_tickets,
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_out, f, indent=2)

    print("Part E5 priority queue complete.")


if __name__ == "__main__":
    main()
