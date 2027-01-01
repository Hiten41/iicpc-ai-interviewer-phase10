"""Evaluate bounded propositions against source-derived observations."""

import dataclasses
import re

from .evidence import clean, short, words

TRIAL_SOURCE = "Engineering rule selected for conservative evidence matching. The development and regression fixtures informed revisions. No probability calibration."
REASON = re.compile(
    r"\b(?:although|however|to avoid|to reduce|only after|to ensure|in exchange|at the expense|in order to)\b|\bbecause\b|\bso (?:that|we|the|it)|\binstead\b|\bavoid|\btrade.?off|\botherwise|\bat the cost|\bbut\b|\bprevent|\bensur",
    re.I,
)
PROPOSAL = re.compile(r"\b(?:would|could|propose|might|should|suggest|wouldn't)\b", re.I)
NEG = re.compile(r"\b(?:not|never|no|without|doesn't|don't|cannot|can't|isn't)\b", re.I)
ACTION = re.compile(
    r"\b(?:return|read|write|append|skip|rais|sor[ts]|reverse|retri|retr[yies]|lock|encod|decod|pars|reject|compar|call|stor|check|validat|ignor|copy|push|pop|import|open|split|increment|decrement|commit|roll.?back|select|delet|update|insert|remov|set|keep|use|limit|default|evict|hash|block|wait|abort|flush|break|continu)\w*\b",
    re.I,
)
DENY = re.compile(
    r"\b(?:I (?:did not|didn't|never) (?:write|build|implement|contribute to|work on) (?:any (?:part|of)|this (?:project|repository)|the (?:project|repository))|I (?:copied|downloaded) (?:the entire|the whole|this entire) (?:project|repository))",
    re.I,
)
CONTRIB = re.compile(
    r"\b(?:I|my (?:part|change|contribution))\s+(?:personally\s+)?(?:added|wrote|fixed|changed|implemented|replaced|built|introduced|tested|was)\b",
    re.I,
)
CONCEPTS = [
    (
        r"""open\([^)\n]{0,100}['"]a[b+t]*['"]""",
        "Opens the file in append mode. Appends new records without replacing existing content.",
    ),
    (
        r"""open\([^)\n]{0,100}['"]w[b+t]*['"]""",
        "Opens the file in write mode and overwrites its previous contents.",
    ),
    (r"\b(?:json\.loads|JSON\.parse)\s*\(", "Parses JSON text into a value."),
    (r"\b(?:json\.dumps|JSON\.stringify)\s*\(", "Encodes a value as JSON text."),
    (r"\b(?:sqlite3\.connect|sqlite_open)\s*\(", "Opens a SQLite database connection."),
    (r"\b(?:sorted|sort)\s*\(", "Sorts the values."),
    (r"\b(?:set\.add|seen\.add)\s*\(", "Adds an item to a set to track seen values."),
    (r"\bpopleft\s*\(", "Removes the oldest item from the front of the queue."),
    (r"\b(?:heappop|heappush)\s*\(", "Uses a heap priority queue."),
    (r"\b(?:sha256|SHA256)\s*\(", "Computes a SHA256 hash."),
    (r"\bfsync\s*\(", "Flushes changes to persistent storage."),
    (
        r"\b(?:mutex|lock)\.(?:acquire|lock)\s*\(|with\s+\w*lock\s*:",
        "Acquires a lock around a critical section.",
    ),
    (r"\bROLLBACK\b", "Contains a database rollback operation."),
]
ALIASES = [
    ({"append", "appending", "appends", "append-only"}, "append"),
    (
        {"truncate", "truncates", "overwrite", "overwrites", "overwriting", "replace", "replaces"},
        "overwrite",
    ),
    ({"fifo", "oldest", "front"}, "oldest"),
    ({"newest", "lifo", "last"}, "newest"),
    ({"ascending", "smallest", "increasing"}, "ascending"),
    ({"descending", "largest", "decreasing"}, "descending"),
]
OPPOSE = [("append", "overwrite"), ("oldest", "newest"), ("ascending", "descending")]


def atoms(text, atomic=True, bounded=True):
    parts = (
        re.split(
            r"(?<=[.!?;])\s+|\n+|\s+but\s+|\s+and\s+(?=(?:it|we|the|I)\s)", text[:2800], flags=re.I
        )
        if atomic
        else [text[:2800]]
    )
    valid = [p for p in parts if clean(p)]
    return [short(p, 460) for p in valid[:5]] if bounded else valid


def concepts(c):
    out = list(c.facts)
    if re.search(r"\.flush\s*\(\s*\).*?\bfsync\s*\(", c.text, re.S):
        out.append("Flushes the stream before syncing the file descriptor to disk.")
    if re.search(r"\.popleft\s*\(", c.text):
        out.append("Removes the leftmost item from the queue.")
    if re.search(r"\.append\s*\(", c.text):
        out.append("Appends an item to the end of the sequence.")
    if not c.path.endswith(".py"):
        for name in c.links:
            if name not in {
                "if",
                "else",
                "for",
                "while",
                "switch",
                "catch",
                "function",
                "return",
                c.symbol,
            } and re.search(r"(?:[.]|::)" + re.escape(name) + r"\s*\(", c.text):
                out.append("Calls " + name + " in " + c.label + ".")
    out.extend(f for pat, f in CONCEPTS if re.search(pat, c.text))
    for m in re.finditer(
        r"(?:\bconst\s+|\bfinal\s+|\bconstexpr\s+|#define\s+)?\b([A-Z][A-Z0-9_]{2,})\s*(?:=|\s)\s*(\d+(?:\.\d+)?)\b",
        c.text,
    ):
        out.append(f"{m[1]} is set to {m[2]}.")
    return list(dict.fromkeys(out))


def tokens(text):
    terms = set(words(text))
    if re.search(r"\bfiles?\b", text, re.I):
        terms.add("file")
    for term in tuple(terms):
        if term in {"flushes", "flushed", "flushing"}:
            terms.add("flush")
        if term in {"synchronizes", "syncs", "fsync", "syncing"}:
            terms.add("sync")
        if term in {"queues", "deque", "enqueued"}:
            terms.add("queue")
        if term in {"durability", "durable", "persist", "persistent", "disk"}:
            terms.add("durability")
        if term in {"remove", "removes", "removing", "popleft"}:
            terms.add("remove")
        if term in {"fifo", "arrival", "oldest", "leftmost"}:
            terms.add("fifo")
    for vals, key in ALIASES:
        if vals & terms:
            terms.add(key)
    return terms


@dataclasses.dataclass
class Finding:
    label: str
    atom: str
    chunk: object = None
    witness: str = ""
    raw: str = ""
    inspected: tuple = ()


def assess(atom, chunks, model=None):
    if not clean(atom):
        return Finding("insufficient", "")
    terms = tokens(atom)
    if not terms:
        return Finding("insufficient", atom)
    proposal = bool(PROPOSAL.search(atom))
    pairs = []
    if not proposal and not NEG.search(atom):
        for c in chunks:
            if (
                {"flush", "sync", "before"} <= terms
                and re.search(r"\.flush\s*\(\s*\).*?\bfsync\s*\(", c.text, re.S)
                and re.search(r"flush\w*\b.*?\bbefore\b.*?\b(?:f?sync|synchroniz)", atom, re.I)
            ):
                return Finding(
                    "supported",
                    atom,
                    c,
                    "Flushes the stream before syncing the file descriptor to disk.",
                    "ordered pair of observed operations",
                )
    for c in chunks:
        for fact in concepts(c):
            ft = tokens(fact)
            common = ft & terms
            numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", fact))
            values = set(re.findall(r"\b\d+(?:\.\d+)?\b", atom))
            if (
                numbers
                and values
                and re.search(r"set to \d", fact)
                and (ft - numbers) & terms - {"set", "value", "limit"}
            ):
                # Bind a comparison to the named constant rather than any number in the answer.
                ident = fact.split(" is set")[0]
                match = re.search(
                    r"\b"
                    + re.escape(ident)
                    + r"\b\s*(?:(?:is|of|to|equals|at|=|:|defaults? to)\s*)?(\d+(?:\.\d+)?)\b",
                    atom,
                    re.I,
                )
                if match:
                    equal = match[1] in numbers
                    return Finding(
                        "proposal"
                        if proposal
                        else ("supported" if equal != bool(NEG.search(atom)) else "contradicted"),
                        atom,
                        c,
                        fact,
                        "named literal",
                    )
            for a, b in OPPOSE:
                if (
                    a in ft
                    and b not in ft
                    and b in terms
                    and a not in terms
                    and (terms & ft - {a, b})
                ):
                    if not NEG.search(atom):
                        return Finding(
                            ("proposal" if REASON.search(atom) else "insufficient")
                            if proposal
                            else "contradicted",
                            atom,
                            c,
                            fact,
                            "opposite operation",
                        )
            if not common:
                continue
            overlap = len(common) / max(1, len(ft))
            pairs.append((overlap, len(common), fact, c))
    pairs.sort(key=lambda row: (-row[0], -row[1], row[3].key, row[2]))
    if not pairs:
        return Finding("insufficient", atom)
    score, n, fact, c = pairs[0]
    if proposal:
        grounded = [
            r
            for r in pairs
            if (terms & tokens(r[2]))
            - {
                "item",
                "value",
                "data",
                "change",
                "result",
                "input",
                "number",
                "step",
                "part",
                "test",
            }
        ]
        if (
            grounded
            and REASON.search(atom)
            and re.search(
                r"\b(?:add|batch|buffer|split|replace|cache|partition|prioriti[sz]e|group|shard|defer|delay|bound|acknowledge|limit|use|keep|move|sort|append|process|retry|wrap|store|queue|check|validate|separate)\w*\b",
                atom,
                re.I,
            )
        ):
            _, _, fact, c = grounded[0]
            return Finding(
                "proposal", atom, c, fact, "grounded alternative with mechanism and consequence"
            )
    exact = short(fact).casefold().rstrip(".") == short(atom).casefold().rstrip(".")
    if exact:
        return Finding("supported", atom, c, fact, "exact technical proposition")
    # A local NLI classifier may confirm related assertions. Its contradiction label alone
    # cannot establish malpractice or overturn an unobserved feature.
    if model and n >= 2 and not proposal:
        top = pairs[:3]
        predictions = model.infer([(r[2], atom) for r in top])
        for row, p in zip(top, predictions):
            if p["entailment"] >= 0.88:
                return Finding(
                    "supported", atom, row[3], row[2], f"NLI entailment={p['entailment']:.4f}"
                )
    if proposal:
        if n >= 1 and ACTION.search(atom) and REASON.search(atom):
            return Finding("proposal", atom, c, fact, "grounded design alternative")
        return Finding("insufficient", atom, c, fact, "proposal needs a mechanism and consequence")
    if (
        not NEG.search(atom)
        and not NEG.search(fact)
        and n >= 2
        and score >= 0.6
        and ACTION.search(atom)
        and (tokens(" ".join(ACTION.findall(atom))) & tokens(" ".join(ACTION.findall(fact))))
    ):
        # Verify the matching subclaim only. Extra assertions never inherit this status.
        return Finding("partial", atom, c, fact, f"fact coverage={score:.3f}; shared terms={n}")
    return Finding("insufficient", atom, c, fact, f"shared terms={n}")
