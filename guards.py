"""Part E3 — Input guard and sliding-window rate limiter."""

import csv
import os
import re

BLOCKED_PHRASES = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)
REPEATED_CHAR_RE = re.compile(r"(.)\1{7,}")


def guard(text: str | None) -> str:
    s = "" if text is None else str(text)
    if s.strip() == "":
        return "empty"
    if len(s) > 300:
        return "too_long"
    low = s.lower()
    if any(phrase in low for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"
    if REPEATED_CHAR_RE.search(s):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls: int = 10, window_seconds: int = 60) -> None:
        self.max_calls = int(max_calls)
        self.window_seconds = float(window_seconds)
        self.allowed_timestamps: list[float] = []

    def allow(self, timestamp: float) -> bool:
        t = float(timestamp)
        lower_bound = t - self.window_seconds
        recent = [ts for ts in self.allowed_timestamps if lower_bound < ts <= t]
        if len(recent) < self.max_calls:
            recent.append(t)
            self.allowed_timestamps = recent
            return True
        self.allowed_timestamps = recent
        return False


def main() -> None:
    os.makedirs("outputs", exist_ok=True)

    guard_rows = []
    with open("data/guard_tests.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            got = guard(row["text"])
            expected = row["expected"]
            guard_rows.append(
                {
                    "test_id": row["test_id"],
                    "expected": expected,
                    "got": got,
                    "pass": got == expected,
                }
            )

    with open("outputs/guard_results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["test_id", "expected", "got", "pass"])
        writer.writeheader()
        writer.writerows(guard_rows)

    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    limiter = RateLimiter(max_calls=10, window_seconds=60)
    rl_rows = [
        {"index": idx, "timestamp": ts, "allowed": limiter.allow(ts)}
        for idx, ts in enumerate(timestamps)
    ]

    with open("outputs/rate_limit_results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "timestamp", "allowed"])
        writer.writeheader()
        writer.writerows(rl_rows)

    print("Part E3 guards complete.")


if __name__ == "__main__":
    main()