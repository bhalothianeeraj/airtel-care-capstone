"""Build data/care.db from Part A outputs, verify constraints, and write Part B count/test reports."""

import csv
import os
import sqlite3

DB_PATH = "data/care.db"
SCHEMA_PATH = "schema.sql"


def connect_db(db_path: str = DB_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def read_csv_rows(path: str) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_tables(con: sqlite3.Connection) -> None:
    plans = read_csv_rows("data/plans.csv")
    con.executemany(
        """
        INSERT INTO plans (plan_id, plan_name, line, monthly_price_inr, data_cap_gb)
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            (
                r["plan_id"],
                r["plan_name"],
                r["line"],
                int(r["monthly_price_inr"]),
                int(r["data_cap_gb"]),
            )
            for r in plans
        ],
    )

    agents = read_csv_rows("data/agents.csv")
    con.executemany(
        """
        INSERT INTO agents (agent_id, agent_name, city, hours_before, hours_after)
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            (
                r["agent_id"],
                r["agent_name"],
                r["city"],
                float(r["hours_before"]),
                float(r["hours_after"]),
            )
            for r in agents
        ],
    )

    subscribers = read_csv_rows("data/clean/subscribers.csv")
    con.executemany(
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract,
            tenure_months, monthly_charges_inr, support_calls_30d, autopay,
            signup_date, cancellation_reason, retention_offer_declined, churned
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                r["subscriber_id"],
                r["name"],
                r["phone"],
                r["city"],
                r["plan_id"],
                r["contract"],
                int(r["tenure_months"]),
                float(r["monthly_charges_inr"]),
                int(r["support_calls_30d"]),
                1 if r["autopay"] == "Yes" else 0,
                r["signup_date"] if r["signup_date"] != "" else None,
                r["cancellation_reason"] if r["cancellation_reason"] != "" else None,
                int(r["retention_offer_declined"]),
                int(r["churned"]),
            )
            for r in subscribers
        ],
    )

    tickets = read_csv_rows("data/clean/tickets.csv")
    con.executemany(
        """
        INSERT INTO tickets (
            ticket_id, subscriber_id, created_at, category, channel,
            priority, city, agent_id, resolution_hours, text
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                r["ticket_id"],
                r["subscriber_id"],
                r["created_at"],
                r["category"],
                r["channel"],
                r["priority"],
                r["city"],
                r["agent_id"],
                float(r["resolution_hours"]) if r["resolution_hours"] != "" else None,
                r["text"],
            )
            for r in tickets
        ],
    )

    usage = read_csv_rows("data/clean/monthly_usage.csv")
    con.executemany(
        """
        INSERT INTO monthly_usage (subscriber_id, month, data_gb)
        VALUES (?, ?, ?)
        """,
        [
            (r["subscriber_id"], r["month"], float(r["data_gb"]))
            for r in usage
        ],
    )

    con.commit()


def run_constraint_tests(con: sqlite3.Connection) -> list[dict[str, str]]:
    existing_phone = con.execute(
        "SELECT phone FROM subscribers ORDER BY subscriber_id LIMIT 1"
    ).fetchone()[0]

    insert_sub_sql = """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract,
            tenure_months, monthly_charges_inr, support_calls_30d, autopay,
            signup_date, cancellation_reason, retention_offer_declined, churned
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    invalid_tests = [
        (
            "fk_unknown_plan",
            insert_sub_sql,
            (
                "S9991", "Test User", "9999990001", "Delhi", "P99",
                "month-to-month", 12, 499.0, 0, 1, "2025-10-31", None, 0, 0,
            ),
        ),
        (
            "pk_duplicate",
            insert_sub_sql,
            (
                "S0001", "Test User", "9999990002", "Delhi", "P01",
                "month-to-month", 12, 299.0, 0, 1, "2025-10-31", None, 0, 0,
            ),
        ),
        (
            "unique_phone",
            insert_sub_sql,
            (
                "S9992", "Test User", existing_phone, "Delhi", "P01",
                "month-to-month", 12, 299.0, 0, 1, "2025-10-31", None, 0, 0,
            ),
        ),
        (
            "not_null_name",
            insert_sub_sql,
            (
                "S9993", None, "9999990003", "Delhi", "P01",
                "month-to-month", 12, 299.0, 0, 1, "2025-10-31", None, 0, 0,
            ),
        ),
        (
            "fk_unknown_subscriber",
            """
            INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category, channel,
                priority, city, agent_id, resolution_hours, text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "T9999", "S9999", "2026-10-01T10:00:00", "billing", "app",
                "Low", "Delhi", "A01", 12.0, "Test ticket",
            ),
        ),
    ]

    results: list[dict[str, str]] = []

    for test_name, sql, params in invalid_tests:
        try:
            con.execute(sql, params)
            raised = "false"
            message = "unexpectedly succeeded"
        except sqlite3.IntegrityError as exc:
            raised = "true"
            message = str(exc)
        finally:
            con.rollback()
        results.append({"test": test_name, "raised": raised, "message": message})

    # Sixth test: verify DEFAULT values for country and support_calls_30d, then roll back
    try:
        con.execute(
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, autopay,
                signup_date, cancellation_reason, retention_offer_declined, churned
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "S9994", "Default Test", "9999990004", "Delhi", "P01",
                "month-to-month", 12, 299.0, 1, "2025-10-31", None, 0, 0,
            ),
        )
        country, support_calls = con.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = ?",
            ("S9994",),
        ).fetchone()
        results.append(
            {
                "test": "defaults",
                "raised": "false",
                "message": f"country={country};support_calls_30d={support_calls}",
            }
        )
    finally:
        con.rollback()

    return results


def write_outputs(con: sqlite3.Connection, constraint_rows: list[dict[str, str]]) -> None:
    os.makedirs("outputs", exist_ok=True)

    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    with open("outputs/db_counts.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["table", "rows"])
        writer.writeheader()
        for tbl in tables:
            count = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            writer.writerow({"table": tbl, "rows": count})

    with open("outputs/constraint_tests.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["test", "raised", "message"])
        writer.writeheader()
        writer.writerows(constraint_rows)


def main() -> None:
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    with open(SCHEMA_PATH, encoding="utf-8") as f:
        schema_sql = f.read()

    con = connect_db(DB_PATH)
    try:
        con.executescript(schema_sql)
        con.execute("PRAGMA foreign_keys = ON")
        load_tables(con)
        constraint_rows = run_constraint_tests(con)
        write_outputs(con, constraint_rows)
    finally:
        con.close()

    print("Database built and constraint tests completed.")


if __name__ == "__main__":
    main()