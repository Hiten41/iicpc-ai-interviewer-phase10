"""Select source once per function, with exact line provenance for both the model and verifier."""

from dataclasses import dataclass
from hashlib import sha256
import re
from .evidence import Chunk, clean, words


@dataclass
class EvidenceBundle:
    origin: Chunk
    ranges: tuple
    complete: bool
    truncated: bool
    errors: tuple
    hash: str

    @property
    def function(self):
        return self.origin.function

    def audit(self):
        from .semantics import facts
        from dataclasses import asdict

        fn = self.function
        return dict(
            repo=self.origin.repo,
            path=self.origin.path,
            symbol=fn.name if fn else self.origin.symbol,
            signature=fn.signature if fn else "",
            sha256=self.hash,
            complete=self.complete,
            truncated=self.truncated,
            errors=self.errors,
            ranges=[c.ref for c in self.ranges],
            dependencies=[
                dict(id=i, **asdict(step))
                for i, step in enumerate(fn.steps)
                if step in fn.dependencies
            ]
            if fn
            else [],
            derived=[asdict(fact) for fact in facts(self)],
        )

    def payload(self):
        return dict(
            ref=self.ranges[0].ref,
            text="\n".join(c.text for c in self.ranges),
            symbol=self.function.name if self.function else self.origin.symbol,
            signature=self.function.signature if self.function else "",
            complete=self.complete,
            truncated=self.truncated,
            errors=self.errors,
            sha256=self.hash,
            ranges=[dict(start=c.start, end=c.end, source=c.text) for c in self.ranges],
        )


def build(c, budget=1250):
    fn = c.function
    lines = fn.lines if fn else (c.original or tuple(c.text.split("\n")))
    first = fn.start if fn else c.start
    digest = fn.digest if fn else sha256("\n".join(lines).encode()).hexdigest()
    errors = fn.errors if fn else ("enclosing function unavailable",)
    full = len("\n".join(lines)) <= budget and all(not s.strip() or clean(s) for s in lines)
    if full:
        wanted = set(range(first, first + len(lines)))
        selected = wanted
    else:
        # Keep return paths and reaching definitions ahead of decorative or nearby lines.
        steps = fn.dependencies if fn else ()
        ordered = sorted(
            steps,
            key=lambda s: 0 if s.kind == "return_statement" else 1 if s.kind == "definition" else 2,
        )
        requested = [n for s in ordered for n in range(s.start, s.end + 1)] + [first]
        wanted = set(requested)
        selected = set()
        used = 0
        for n in dict.fromkeys(requested):
            line = lines[n - first]
            if used + len(line) + 1 <= budget and (not line.strip() or clean(line)):
                used += len(line) + 1
                selected.add(n)
    spans = []
    for n in sorted(selected):
        if spans and spans[-1][1] + 1 == n:
            spans[-1][1] = n
        else:
            spans.append([n, n])
    ranges = tuple(
        Chunk(
            c.repo,
            c.path,
            a,
            b,
            fn.name if fn else c.symbol,
            "\n".join(lines[a - first : b - first + 1]),
            (),
            (),
            function=fn,
        )
        for a, b in spans
    )
    if wanted - selected:
        errors = (*errors, "required lines exceed budget or are excluded")
    return EvidenceBundle(
        c, ranges, bool(fn and not errors and wanted <= selected), not full, errors, digest
    )


def choose(refs, question):
    """Rank scopes by the question. An answer cannot nominate a different method."""
    groups = {}
    for c in refs:
        key = (c.repo, c.path, c.function.start if c.function else c.start)
        groups.setdefault(key, c)
    q = set(words(question))
    explicit = bool(re.search(r"\b(?:test file|test case|unit test)\b", question, re.I))

    def rank(pair):
        order, c = pair
        is_test = bool(re.search(r"(?:^|/)(?:test|tests)(?:/|_)|Test\.", c.path, re.I))
        terms = set(words(c.function.name if c.function else c.symbol))
        return (is_test and not explicit, not bool(terms & q), not bool(c.function), order)

    return [c for _, c in sorted(enumerate(groups.values()), key=rank)]
