"""E3: guard rails for the user's input, and a rate limiter."""
import re

import pandas as pd

BLOCKED = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]


def guard(text):
    """Return the FIRST matching decision, checked in this order:
    empty, too_long, blocked_keyword, repeated_chars, otherwise allow."""
    if text.strip() == "":                           # nothing left after trimming
        return "empty"
    if len(text) > 300:                              # length as typed (no trimming)
        return "too_long"
    lowered = text.lower()
    if any(word in lowered for word in BLOCKED):     # the whole phrase, not the word "ignore"
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", text):                # any character 8 or more times in a row
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allow at most max_calls calls inside any window of window_seconds."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window = window_seconds
        self.allowed_times = []                      # timestamps of calls we allowed

    def allow(self, timestamp):
        # count allowed calls in the half-open interval (t - 60, t]
        recent = [t for t in self.allowed_times if timestamp - self.window < t <= timestamp]
        if len(recent) < self.max_calls:
            self.allowed_times.append(timestamp)     # a denied call is NOT counted
            return True
        return False


def main():
    tests = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    rows = []
    for test_id, text, expected in zip(tests["test_id"], tests["text"], tests["expected"]):
        got = guard(text)
        rows.append((test_id, expected, got, got == expected))
    out = pd.DataFrame(rows, columns=["test_id", "expected", "got", "pass"])
    out.to_csv("outputs/guard_results.csv", index=False)
    print(out.to_string(index=False))

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    times = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rate = [(i, t, limiter.allow(t)) for i, t in enumerate(times)]
    pd.DataFrame(rate, columns=["index", "timestamp", "allowed"]).to_csv(
        "outputs/rate_limit_results.csv", index=False)
    print(pd.DataFrame(rate, columns=["index", "timestamp", "allowed"]).to_string(index=False))


if __name__ == "__main__":
    main()