"""Turn an observed operator or call edge into a testable interview prompt."""

import re

BOUNDARIES = (
    (
        r"\b(?:fsync|fdatasync)\s*\(",
        "If the process exits just before the sync call, which previously acknowledged change can a reader rely on, and how would you test it?",
    ),
    (
        r"\b(?:json\.loads|JSON\.parse)\s*\(",
        "What observable result does a truncated JSON input produce here, and which test would pin that behavior down?",
    ),
    (
        r"\b(?:json\.dumps|JSON\.stringify)\s*\(",
        "What should the caller observe for an input this serializer cannot represent?",
    ),
    (
        r"\b(?:popleft|pollFirst|removeFirst)\s*\(",
        "What observable difference would removing from the opposite end make after two distinct inputs arrive?",
    ),
    (
        r"\b(?:sort|sorted)\s*\(",
        "How would equal sort keys and a tenfold increase in inputs affect the result and cost here?",
    ),
    (
        r"\b(?:sqlite3\.connect|BEGIN TRANSACTION|ROLLBACK)\b",
        "If the process stops halfway through the write, which state should a second connection observe?",
    ),
    (
        r"\b(?:mutex|lock)\.(?:acquire|lock)\s*\(|with\s+\w*lock\s*:",
        "Which interleaving would expose an error if this lock were narrowed or removed?",
    ),
    (
        r"\b(?:fetch|sendRequest)\s*\(",
        "What state does the caller retain if the remote request succeeds but its response is lost?",
    ),
    (
        r"\b(?:getItem|setItem)\s*\(",
        "How should a caller distinguish missing state from an interrupted update in this storage path?",
    ),
    (
        r"\b(?:heappop|heappush)\s*\(",
        "Which invariant would fail if a queued item's priority changed in place, and how would you detect it?",
    ),
    (
        r"\b(?:open|fopen)\([^)\n]{0,100}['\"]a",
        "What would a reader observe if a write stopped halfway through a record, and how would you recover the next read?",
    ),
)


def boundary(chunk):
    for pattern, question in BOUNDARIES:
        if re.search(pattern, chunk.text, re.I):
            return f"In {chunk.label} at {chunk.path}, {question[0].lower() + question[1:]}"
    return None


def neighbor(chunk, pool):
    return next(
        (
            other
            for other in pool
            if other.path != chunk.path and other.symbol and other.symbol in chunk.links
        ),
        None,
    )
