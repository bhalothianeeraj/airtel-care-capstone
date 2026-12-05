"""Part A, Tasks 3, 5 & 6: Audit, clean, validate, hash-verify, and run imputation experiment."""
import hashlib
import json
import os
import random
import re

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import write_validation_report

MISSING_TOKENS = {"", "NA", "null", "None"}

CLEAN_SUB_COLS = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid",
]

TICKET_COLS = [
    "ticket_id",
    "subscriber_id",
    "created_at",
    "category",
    "channel",
    "priority",
    "city",
    "agent_id",
    "resolution_hours",
    "text",
]


def _is_missing_series(series):
    return series.str.strip().isin(MISSING_TOKENS)


def run_audit(raw_path="data/raw_subscribers.csv", plans_path="data/plans.csv"):
    raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    valid_plans = set(pd.read_csv(plans_path, dtype=str)["plan_id"])

    exact_dups = int(raw.duplicated().sum())
    key_dups_after_exact = int(raw.drop_duplicates().duplicated(subset=["subscriber_id"]).sum())

    miss_tenure = _is_missing_series(raw["tenure_months"])
    miss_charges = _is_missing_series(raw["monthly_charges_inr"])
    miss_calls = _is_missing_series(raw["support_calls_30d"])
    miss_plan = _is_missing_series(raw["plan_id"])

    tenure_num = pd.to_numeric(raw["tenure_months"].mask(miss_tenure), errors="coerce")
    charges_num = pd.to_numeric(raw["monthly_charges_inr"].mask(miss_charges), errors="coerce")
    total_num = pd.to_numeric(raw["total_billed_inr"], errors="coerce")

    tenure_oor = (tenure_num < 1) | (tenure_num > 72)
    charges_nonpos = charges_num <= 0

    valid_for_billing = tenure_num.notna() & (~tenure_oor) & charges_num.notna() & (~charges_nonpos)
    billing_mismatch = valid_for_billing & ((total_num - tenure_num * charges_num).abs() > 1e-6)

    unparseable_dates = pd.to_datetime(raw["signup_date"], format="%Y-%m-%d", errors="coerce").isna()
    unknown_plan = (~miss_plan) & (~raw["plan_id"].str.strip().isin(valid_plans))

    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", exact_dups),
        ("key_duplicate_rows_after_exact", key_dups_after_exact),
        ("missing_tenure_months", int(miss_tenure.sum())),
        ("missing_monthly_charges_inr", int(miss_charges.sum())),
        ("missing_support_calls_30d", int(miss_calls.sum())),
        ("missing_plan_id", int(miss_plan.sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int(tenure_oor.sum())),
        ("monthly_charges_not_positive", int(charges_nonpos.sum())),
        ("billing_total_mismatch", int(billing_mismatch.sum())),
        ("unparseable_signup_date", int(unparseable_dates.sum())),
        ("unknown_plan_id", int(unknown_plan.sum())),
    ]

    audit_df = pd.DataFrame(checks, columns=["check", "value"])
    audit_df.to_csv("outputs/audit_report.csv", index=False)
    return audit_df


def _collapse_spaces(value):
    return re.sub(r"\s+", " ", value.strip())


def clean_subscribers(raw_df, valid_plans):
    df = raw_df.copy()

    # Step 1: Trim and collapse repeated inner spaces in every column
    for col in df.columns:
        df[col] = df[col].map(_collapse_spaces)

    # Step 2: Turn missing tokens into NaN except cancellation_reason
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].where(~df[col].isin(MISSING_TOKENS), np.nan)

    # Step 3: Normalize name, phone, contract, city
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].map(lambda x: re.sub(r"\D", "", x)[-10:] if pd.notna(x) else x)
    df["contract"] = (
        df["contract"]
        .str.lower()
        .str.replace(" ", "-", regex=False)
        .replace({"mnth-to-month": "month-to-month"})
    )
    df["city"] = df["city"].str.title()

    # Step 4: Drop exact duplicates (keep first), then stale key duplicates (keep latest last_updated, tie -> later row)
    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_dropped = before_exact - len(df)

    before_stale = len(df)
    df["_row_order"] = range(len(df))
    df = (
        df.sort_values(["subscriber_id", "last_updated", "_row_order"], ascending=[True, True, True])
        .drop_duplicates(subset=["subscriber_id"], keep="last")
        .drop(columns=["_row_order"])
        .copy()
    )
    stale_dropped = before_stale - len(df)

    # Step 5: Reject missing or unknown plan_id
    rejected = []
    missing_plan_mask = df["plan_id"].isna()
    unknown_plan_mask = (~missing_plan_mask) & (~df["plan_id"].isin(valid_plans))

    for sid in df.loc[missing_plan_mask, "subscriber_id"]:
        rejected.append({"entity": "subscriber", "record_id": sid, "reason": "missing_plan_id"})
    for sid in df.loc[unknown_plan_mask, "subscriber_id"]:
        rejected.append({"entity": "subscriber", "record_id": sid, "reason": "unknown_plan_id"})

    df = df.loc[~(missing_plan_mask | unknown_plan_mask)].copy()

    # Step 6: Numeric conversions and impossible values -> missing
    for col in ["tenure_months", "monthly_charges_inr", "total_billed_inr", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan

    # Step 7: Imputation + boolean flags
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_medians)

    # Step 8: Parse signup_date
    parsed_dates = pd.to_datetime(df["signup_date"], format="%Y-%m-%d", errors="coerce")
    df["signup_date_invalid"] = parsed_dates.isna()
    df["signup_date"] = parsed_dates.dt.strftime("%Y-%m-%d").fillna("")

    # Step 9: Flag billing mismatch on non-imputed rows only
    df["billing_mismatch"] = (
        (~df["tenure_months_imputed"])
        & (~df["monthly_charges_inr_imputed"])
        & ((df["total_billed_inr"] - df["tenure_months"] * df["monthly_charges_inr"]).abs() > 1e-6)
    )

    # Step 10: Sort, cast integers, select exact 19 columns
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = df[col].round().astype(int)

    stats = {
        "exact_duplicates_dropped": int(exact_dropped),
        "stale_key_duplicates_dropped": int(stale_dropped),
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": len(df),
    }
    return df[CLEAN_SUB_COLS], rejected, stats


def clean_all():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    valid_plans = set(pd.read_csv("data/plans.csv", dtype=str)["plan_id"])

    clean_subs, rejected_rows, stats = clean_subscribers(raw_df, valid_plans)
    clean_subs.to_csv("data/clean/subscribers.csv", index=False)
    valid_subs = set(clean_subs["subscriber_id"])

    # Clean tickets from MockTicketAPI
    ticket_rows, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    tickets_df = pd.DataFrame(ticket_rows)[TICKET_COLS]
    orphan_ticket_mask = ~tickets_df["subscriber_id"].isin(valid_subs)
    for tid in tickets_df.loc[orphan_ticket_mask, "ticket_id"]:
        rejected_rows.append({"entity": "ticket", "record_id": tid, "reason": "orphan_subscriber"})

    clean_tickets = tickets_df.loc[~orphan_ticket_mask].copy()
    clean_tickets["created_at"] = pd.to_datetime(clean_tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    clean_tickets = clean_tickets.sort_values("ticket_id").reset_index(drop=True)
    clean_tickets.to_csv("data/clean/tickets.csv", index=False)

    # Clean monthly usage
    usage_df = pd.read_csv("data/monthly_usage.csv", dtype={"subscriber_id": str, "month": str})
    orphan_usage_mask = ~usage_df["subscriber_id"].isin(valid_subs)
    for _, row in usage_df.loc[orphan_usage_mask].iterrows():
        rejected_rows.append(
            {"entity": "monthly_usage", "record_id": f"{row['subscriber_id']}|{row['month']}", "reason": "orphan_subscriber"}
        )

    clean_usage = usage_df.loc[~orphan_usage_mask].copy()
    clean_usage.to_csv("data/clean/monthly_usage.csv", index=False)

    pd.DataFrame(rejected_rows, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False
    )

    stats["tickets_out"] = len(clean_tickets)
    stats["usage_rows_out"] = len(clean_usage)
    stats["rejected_tickets"] = int(orphan_ticket_mask.sum())
    stats["rejected_usage_rows"] = int(orphan_usage_mask.sum())
    return clean_subs, stats


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run_imputation_experiment(clean_subs):
    eligible = clean_subs.loc[~clean_subs["monthly_charges_inr_imputed"]].reset_index(drop=True)
    rng = random.Random(7)
    holdout_idx = rng.sample(range(len(eligible)), 200)
    holdout_set = set(holdout_idx)

    train = eligible.drop(index=holdout_set)
    test = eligible.iloc[holdout_idx]
    actual = test["monthly_charges_inr"]

    global_mean_pred = train["monthly_charges_inr"].mean()
    global_median_pred = train["monthly_charges_inr"].median()
    plan_medians = train.groupby("plan_id")["monthly_charges_inr"].median()
    plan_median_pred = test["plan_id"].map(plan_medians)

    results = pd.DataFrame(
        [
            {"strategy": "global_mean", "mae_inr": round(float((actual - global_mean_pred).abs().mean()), 2)},
            {"strategy": "global_median", "mae_inr": round(float((actual - global_median_pred).abs().mean()), 2)},
            {"strategy": "plan_median", "mae_inr": round(float((actual - plan_median_pred).abs().mean()), 2)},
        ]
    )
    results.to_csv("outputs/imputation_experiment.csv", index=False)
    return results


def main():
    run_audit()

    # Two separate full runs to verify byte-identical repeatability
    clean_subs, _ = clean_all()
    sha1 = sha256_file("data/clean/subscribers.csv")

    clean_subs, stats = clean_all()
    sha2 = sha256_file("data/clean/subscribers.csv")

    stats["sha256_run1"] = sha1
    stats["sha256_run2"] = sha2
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    write_validation_report()
    exp = run_imputation_experiment(clean_subs)

    print("Part A clean_log:", json.dumps(stats, indent=2))
    print("\nImputation experiment:\n", exp.to_string(index=False))


if __name__ == "__main__":
    main()