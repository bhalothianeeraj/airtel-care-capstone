"""Part A, Task 2: Paginated, rate-limited ticket ingestion against mock_api.py."""
import json
import os
import re
import time
import requests

from mock_api import MockTicketAPI


def _request_with_retry(api, page, per_page, headers, sleep, stats):
    """Fetch a single page with retry/backoff on 429 and Timeout; fail fast on 400/401."""
    consecutive_failures = 0
    while True:
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            consecutive_failures += 1
            if consecutive_failures >= 5:
                raise RuntimeError(f"Page {page} failed after 5 consecutive timeouts")
            wait = 2 ** (consecutive_failures - 1)
            sleep(wait)
            stats["simulated_wait_seconds"] += wait
            continue

        if resp.status_code in (400, 401):
            raise RuntimeError(f"HTTP {resp.status_code} on page {page}")

        if resp.status_code == 429:
            stats["rate_limited_429"] += 1
            consecutive_failures += 1
            if consecutive_failures >= 5:
                raise RuntimeError(f"Page {page} failed after 5 consecutive 429 responses")
            retry_after = resp.headers.get("Retry-After")
            wait = int(retry_after) if retry_after is not None else 2 ** (consecutive_failures - 1)
            sleep(wait)
            stats["simulated_wait_seconds"] += wait
            continue

        if not resp.ok:
            raise RuntimeError(f"Unexpected HTTP {resp.status_code} on page {page}")

        return resp.json()


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Fetch all ticket pages, deduplicate by ticket_id (keep first), and return (rows, stats)."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    raw_rows = []
    page = 1
    while True:
        batch = _request_with_retry(api, page, per_page, headers, sleep, stats)
        if not batch:
            break
        stats["pages_with_data"] += 1
        raw_rows.extend(batch)
        page += 1

    seen = set()
    unique_rows = []
    for row in raw_rows:
        tid = row["ticket_id"]
        if tid not in seen:
            seen.add(tid)
            unique_rows.append(row)

    stats["raw_rows_fetched"] = len(raw_rows)
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(raw_rows) - len(unique_rows)
    stats["api_calls"] = api.calls
    return unique_rows, stats


def main():
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    _, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    # Verify fail-fast 401 handling without Authorization header
    auth_api = MockTicketAPI()
    auth_stats = {"rate_limited_429": 0, "timeouts": 0, "simulated_wait_seconds": 0}
    auth_status = None
    try:
        _request_with_retry(auth_api, page=1, per_page=50, headers={}, sleep=lambda s: None, stats=auth_stats)
    except RuntimeError as exc:
        match = re.search(r"\b(400|401)\b", str(exc))
        auth_status = int(match.group(1)) if match else None

    stats["auth_failure_status"] = auth_status
    stats["auth_failure_retried"] = auth_api.calls > 1

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()