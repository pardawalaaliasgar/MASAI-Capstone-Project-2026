import re
from collections import deque
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent

BLOCKED_KEYWORDS = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)
REPEATED_CHARACTERS = re.compile(r"(.)\1{7,}", re.DOTALL)


def guard(text: str) -> str:
    if not text.strip():
        return "empty"
    if len(text) > 300:
        return "too_long"

    lowered = text.lower()
    if any(keyword in lowered for keyword in BLOCKED_KEYWORDS):
        return "blocked_keyword"
    if REPEATED_CHARACTERS.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls: int = 10, window_seconds: float = 60):
        if max_calls < 1:
            raise ValueError("max_calls must be at least 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be greater than 0")
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._allowed_timestamps = deque()

    def allow(self, timestamp: float) -> bool:
        cutoff = timestamp - self.window_seconds
        while self._allowed_timestamps and self._allowed_timestamps[0] <= cutoff:
            self._allowed_timestamps.popleft()
        if len(self._allowed_timestamps) >= self.max_calls:
            return False
        self._allowed_timestamps.append(timestamp)
        return True


def main() -> None:
    tests = pd.read_csv(ROOT / "data" / "guard_tests.csv", keep_default_na=False)
    tests["got"] = tests["text"].map(guard)
    tests["pass"] = tests["expected"] == tests["got"]
    tests[["test_id", "expected", "got", "pass"]].to_csv(
        ROOT / "outputs" / "guard_results.csv", index=False
    )

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70)
    rate_limit_results = [
        {
            "index": index,
            "timestamp": timestamp,
            "allowed": limiter.allow(timestamp),
        }
        for index, timestamp in enumerate(timestamps)
    ]
    pd.DataFrame(
        rate_limit_results, columns=["index", "timestamp", "allowed"]
    ).to_csv(ROOT / "outputs" / "rate_limit_results.csv", index=False)

    print(tests[["test_id", "expected", "got", "pass"]].to_string(index=False))
    print(pd.DataFrame(rate_limit_results).to_string(index=False))


if __name__ == "__main__":
    main()
