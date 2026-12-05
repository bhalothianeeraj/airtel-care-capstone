"""Reconcile Part B SQLite queries against pandas and DuckDB, write unpaged q01 count, and time engines.

Rounding note: SQLite ROUND() rounds exact halves away from zero (half-up), whereas pandas .round()
uses round-half-to-even (banker's rounding). Because the two engines can differ by exactly 0.01 on
an exact half (for example, S1861 in q08: SQLite -15.63 vs pandas -15.62), numeric comparisons use
atol = 0.01 + 1e-9 (with rtol = 0) to account for both the rounding convention and binary float error.
"""

import os
import re
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

DB_PATH = "data/care.db"
QUERIES_PATH = "queries.sql"


def load_named_queries(path: str = QUERIES_PATH) -> dict[str, str]:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {
        name: sql.strip().rstrip(";")
        for name, sql in zip(parts[1::2], parts[2::2])
    }


def frames_match(df_sql: pd.DataFrame, df_other: pd.DataFrame) -> bool:
    if df_sql.shape != df_other.shape:
        return False
    if list(df_sql.columns) != list(df_other.columns):
        return False

    for col in df_sql.columns:
        if pd.api.types.is_numeric_dtype(df_sql[col]):
            a = df_sql[col].to_numpy(dtype=float)
            b = df_other[col].to_numpy(dtype=float)
            if not np.isclose(a, b, atol=0.01 + 1e-9, rtol=0, equal_nan=True).all():
                return False
        else:
            a = df_sql[col].astype(str).to_numpy()
            b = df_other[col].astype(str).to_numpy()
            if not (a == b).all():
                return False
    return True


def pandas_q02(plans: pd.DataFrame, subscribers: pd.DataFrame) -> pd.DataFrame:
    merged = plans.merge(subscribers, on="plan_id", how="inner")
    out = (
        merged.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", lambda s: 100.0 * s.mean()),
        )
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = out["churn_rate_pct"].round(2)
    return out


def pandas_q03(plans: pd.DataFrame, subscribers: pd.DataFrame) -> pd.DataFrame:
    merged = plans.merge(subscribers[["subscriber_id", "plan_id"]], on="plan_id", how="left")
    out = (
        merged.groupby(["plan_id", "plan_name"], as_index=False)["subscriber_id"]
        .count()
        .rename(columns={"subscriber_id": "subscribers"})
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    return out


def pandas_q05(tickets: pd.DataFrame) -> pd.DataFrame:
    billing_subs = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router_subs = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame(
        [
            {
                "n_union_all": len(billing_subs) + len(router_subs),
                "n_union": len(billing_subs | router_subs),
                "n_intersect": len(billing_subs & router_subs),
                "n_billing_only": len(billing_subs - router_subs),
            }
        ]
    )


def pandas_q07(subscribers: pd.DataFrame) -> pd.DataFrame:
    df = subscribers[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    df["city_avg_charges_inr"] = (
        df.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    )
    df = df.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True],
    )
    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    df["dense_rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )
    out = (
        df.loc[
            df["row_num"] <= 3,
            [
                "city",
                "subscriber_id",
                "monthly_charges_inr",
                "row_num",
                "rnk",
                "dense_rnk",
                "city_avg_charges_inr",
            ],
        ]
        .sort_values(["city", "row_num"])
        .reset_index(drop=True)
    )
    return out


def pandas_q08(monthly_usage: pd.DataFrame) -> pd.DataFrame:
    u = monthly_usage.sort_values(["subscriber_id", "month"]).reset_index(drop=True)
    u["usage_sep_gb"] = u.groupby("subscriber_id", sort=False)["data_gb"].shift(1)
    u["usage_3m_avg_gb"] = (
        u.groupby("subscriber_id", sort=False)["data_gb"]
        .rolling(3, min_periods=1)
        .mean()
        .droplevel(0)
        .round(2)
    )
    oct_df = u.loc[u["month"] == "2026-10"].copy()
    oct_df["usage_oct_gb"] = oct_df["data_gb"]
    oct_df["usage_change_pct"] = (
        100.0 * (oct_df["usage_oct_gb"] - oct_df["usage_sep_gb"]) / oct_df["usage_sep_gb"]
    ).round(2)
    out = (
        oct_df[
            [
                "subscriber_id",
                "usage_oct_gb",
                "usage_sep_gb",
                "usage_change_pct",
                "usage_3m_avg_gb",
            ]
        ]
        .sort_values("subscriber_id")
        .reset_index(drop=True)
    )
    return out


def duckdb_q07(subscribers: pd.DataFrame, sql_q07: str) -> pd.DataFrame:
    _ = subscribers  # referenced by DuckDB SQL engine
    return duckdb.sql(sql_q07).df()


def duckdb_q08(monthly_usage: pd.DataFrame, sql_q08: str) -> pd.DataFrame:
    _ = monthly_usage  # referenced by DuckDB SQL engine
    return duckdb.sql(sql_q08).df()


def time_call(fn, *args):
    start = time.perf_counter()
    res = fn(*args)
    elapsed = round(time.perf_counter() - start, 6)
    return res, elapsed


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    queries = load_named_queries()

    plans = pd.read_csv("data/plans.csv")
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    monthly_usage = pd.read_csv("data/clean/monthly_usage.csv")

    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")

    try:
        # 1. Unpaged q01 row count
        q01_unpaged_sql = """
            SELECT COUNT(*)
            FROM subscribers
            WHERE city IN ('Delhi', 'Pune')
              AND monthly_charges_inr BETWEEN 600 AND 900
              AND name LIKE 'A%'
        """
        q01_unpaged_count = con.execute(q01_unpaged_sql).fetchone()[0]
        with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
            f.write(f"{q01_unpaged_count}\n")

        # 2. Load SQLite results (and time q07 & q08)
        sql_q02 = pd.read_sql_query(queries["q02_plan_summary"], con)
        sql_q03 = pd.read_sql_query(queries["q03_plan_leftjoin"], con)
        sql_q05 = pd.read_sql_query(queries["q05_set_operations"], con)
        sql_q07, sqlite_q07_sec = time_call(pd.read_sql_query, queries["q07_top_per_city"], con)
        sql_q08, sqlite_q08_sec = time_call(pd.read_sql_query, queries["q08_usage_trend"], con)
    finally:
        con.close()

    # 3. Compute pandas and DuckDB results (and time q07 & q08)
    pd_q02 = pandas_q02(plans, subscribers)
    pd_q03 = pandas_q03(plans, subscribers)
    pd_q05 = pandas_q05(tickets)
    pd_q07, pandas_q07_sec = time_call(pandas_q07, subscribers)
    pd_q08, pandas_q08_sec = time_call(pandas_q08, monthly_usage)

    ddb_q07, duckdb_q07_sec = time_call(duckdb_q07, subscribers, queries["q07_top_per_city"])
    _, duckdb_q08_sec = time_call(duckdb_q08, monthly_usage, queries["q08_usage_trend"])

    # 4. Write reconciliation table (6 rows: 5 pandas + 1 duckdb)
    reconciliation_rows = [
        ("q02", "pandas", sql_q02, pd_q02),
        ("q03", "pandas", sql_q03, pd_q03),
        ("q05", "pandas", sql_q05, pd_q05),
        ("q07", "pandas", sql_q07, pd_q07),
        ("q08", "pandas", sql_q08, pd_q08),
        ("q07", "duckdb", sql_q07, ddb_q07),
    ]
    rec_df = pd.DataFrame(
        [
            {
                "query": qname,
                "engine": engine,
                "rows_sql": len(df_sql),
                "rows_other": len(df_other),
                "match": frames_match(df_sql, df_other),
            }
            for qname, engine, df_sql, df_other in reconciliation_rows
        ]
    )
    rec_df.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

    # 5. Write engine timing comparison (6 rows)
    timing_df = pd.DataFrame(
        [
            {"engine": "sqlite", "query": "q07", "seconds": sqlite_q07_sec},
            {"engine": "sqlite", "query": "q08", "seconds": sqlite_q08_sec},
            {"engine": "pandas", "query": "q07", "seconds": pandas_q07_sec},
            {"engine": "pandas", "query": "q08", "seconds": pandas_q08_sec},
            {"engine": "duckdb", "query": "q07", "seconds": duckdb_q07_sec},
            {"engine": "duckdb", "query": "q08", "seconds": duckdb_q08_sec},
        ]
    )
    timing_df.to_csv("outputs/engine_comparison.csv", index=False)

    print("Reconciliation and engine comparison complete.")


if __name__ == "__main__":
    main()