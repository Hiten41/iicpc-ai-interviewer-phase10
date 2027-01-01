"""Opt-in interview policy. Does not infer skills or identity from a résumé."""

import re
from .ground8 import digest as source_digest
from collections import Counter
from .evidence import clean, short, words, diff_observation
from .judge import ACTION, REASON
from .provenance import normalize

COMMON = set(
    "how which why can will would work for with testable own and explain what project use code able your change requirement experience about".split()
)
TOPICS = (
    ("test tests testing assertion assertions pytest unittest coverage regression", "test"),
    ("git commits commit versioning history patch diff", "git"),
    ("database sql sqlite queries query joins", "sql"),
    ("http api endpoint endpoints requests rest", "http"),
    ("tradeoff tradeoffs alternative alternatives constraint constraints design", "design"),
    ("multifile programming program modules", "program"),
)
ALIASES = {s: v for names, v in TOPICS for s in names.split()}
SENSITIVE = re.compile(
    r"\b(?:ethnicity|religion|marital|disabilit\w*|pregnan\w*|gender|nationality|date of birth|sexual orientation|your age|political|racial|caste)\b",
    re.I,
)


def tags(s):
    s = re.sub(r"\b(?:version|source)[ -]control\b", "git", s, flags=re.I)
    return {ALIASES.get(x, x) for x in re.findall(r"[a-z][a-z0-9]+", s.lower()) if x not in COMMON}


def match_requirement(reqs, question):
    """Require a distinctive topic or multiple shared terms, abstaining on ties."""
    q = tags(question)
    scores = []
    for requirement, _ in reqs:
        if normalize(requirement).casefold() in normalize(question).casefold():
            return requirement
        head = tags(requirement.partition(":")[0])
        hit = tags(requirement) & q
        strong = head & hit
        if strong & set(ALIASES.values()) or (strong and len(hit) >= 2) or len(hit) >= 3:
            scores.append((len(strong), len(hit), requirement))
    scores.sort(reverse=True)
    if scores and (len(scores) == 1 or scores[0][:2] != scores[1][:2]):
        return scores[0][-1]


def exact_topic(reqs, question, anchor):
    """A single heading naming the actual called function can carry a second, limited score."""
    if not anchor or not anchor.symbol:
        return None
    named = r"(?<!\w)" + re.escape(anchor.symbol) + r"(?!\w)"
    if not (
        re.search(named + r"\s*\(", question)
        or (anchor.path in question and re.search(named, question.replace(anchor.path, "")))
    ):
        return None
    matches = [
        req
        for req, _ in reqs
        if ":" in req and req.split(":", 1)[0].strip().casefold() == anchor.symbol.casefold()
    ]
    return matches[0] if len(matches) == 1 else None


def admissible(q):
    return (
        clean(q) and not SENSITIVE.search(q) and len(q) <= 570 and "\n" not in q and "\r" not in q
    )


def enrich(system, repos):
    paths = {r["name"]: r["path"] for r in repos}
    for c in system.cards:
        chunk = c["chunk"]
        if not chunk or c["kind"] not in ("history", "contribution"):
            continue
        sha = system.history[chunk.repo].get(chunk.path)
        if not sha:
            continue
        if chunk.key not in system.facts:
            fact = diff_observation(paths[chunk.repo], chunk.path, sha)
            if fact:
                system.facts[chunk.key] = fact
        if chunk.key not in system.facts:
            continue
        # Keep the changed line out of the question. The candidate must supply it.
        c.update(
            question=f"In {chunk.path} at {sha[:9]}, which line, if any, did you personally add or remove and how did you check its effect?",
            evidence=[chunk.ref, dict(type="commit", repo=chunk.repo, commit=sha)],
        )
    system.cards = [c for c in system.cards if admissible(c["question"])]


def choose(system):
    turns = system.turns
    left = 10 - len(turns)
    used = {t["q"] for t in turns}
    remain = [c for c in system.cards if c["question"] not in used]
    if not left or not remain:
        return None
    areas = Counter(t["area"] for t in turns)
    projects = Counter(t["project"] for t in turns)
    asked = {t["req"] for t in turns if t["req"]}
    must = {r for r, kind in system.req if kind == "must"}
    missing = must - asked
    core = {"understanding", "design_reasoning", "ownership"}
    needed = core - set(areas)
    if system.mode == "ai_only":
        if len(turns) >= 4 and all(not t["has_content"] for t in turns[-4:]):
            return None
        if (
            core <= {t["area"] for t in turns if t["level"]}
            and all(projects[p["name"]] for p in system.projects)
            and all(any(t["level"] and t["req"] == r for t in turns) for r, _ in system.req)
        ):
            return None
    last = turns[-1] if turns else {}
    # Reserve room for the other skills and the outstanding must-haves.
    reserve = len(needed) + len(missing)
    # In autonomous mode the first four answers can end the interview.
    # Ask each available area before spending one of those slots on a probe.
    opening = system.mode == "ai_only" and len(turns) < 4 and any(
        c["area"] not in areas for c in remain
    )
    if (
        not opening
        and left > reserve
        and last.get("kind") != "probe"
        and sum(t["kind"] == "probe" for t in turns) < 2
    ):
        a = last.get("chunk")
        status = last.get("status")
        if last.get("unresolved") and last.get("kind") == "override":
            q = "Which project, source file and concrete behavior would let us check that answer?"
            if q not in used:
                return dict(
                    area=last["area"],
                    repo=None,
                    project="",
                    chunk=None,
                    req=None,
                    kind="probe",
                    question=q,
                    reason="The question could not be linked to a repository.",
                    evidence=last["ev"],
                )
        if (
            a
            and status in ("contradicted", "partial", "insufficient")
            and last["area"] != "ownership"
            and last.get("answer_terms")
        ):
            stem = {
                "contradicted": "Which input would distinguish your prediction from the other possible outcome",
                "partial": "What is the missing step between the input and the observed result",
                "insufficient": "What single input and exact result would let us verify your account",
            }[status]
            q = f"{stem} at {a.label} in {a.path}?"
            if q not in used and admissible(q):
                return dict(
                    area=last["area"],
                    project=last["project"],
                    repo=a.repo,
                    chunk=a,
                    req=last["req"],
                    question=q,
                    reason=f"Turn {len(turns)} left the behavior unresolved ({status}).",
                    evidence=last["ev"],
                    kind="probe",
                )

    def priority(c):
        a, project, r = c["area"], c["project"], c["req"]
        need = a in needed or r in missing
        unseen = not projects[project]
        history = c["kind"] in ("history", "contribution") and c["chunk"].key in system.facts
        prior = [t for t in turns if t["project"] == project and t["area"] == a]
        pending = history and any(t["patch"] or t["denial"] for t in prior)
        # The first four meaningful turns should sample all four areas.
        return (
            not need if left <= reserve else False,
            bool(areas[a]),
            a == "job_fit" and r not in missing,
            not pending,
            not need,
            bool(r and r in asked),
            not unseen,
            a == "ownership" and not history,
            len(prior),
            projects[project],
            c["kind"] not in ("resolved_call", "branch", "history", "flow"),
        )

    return min(remain, key=priority)


def opposite_arithmetic(h, question, answer):
    """Only refute a complete single-return signed-offset claim with a counterexample."""
    import ast
    import textwrap
    from .judge import Finding
    from .contracts10 import expr
    from .evidence import Chunk

    selection = (h or {}).get("selection", {})
    ranges = selection.get("ranges")
    if not ranges or selection.get("ambiguous") or ranges[0].get("kind") != "root":
        return
    uid = ranges[0].get("uid", "")
    if any(k == uid for k, _ in selection.get("skipped", [])):
        return
    match = re.fullmatch(
        r"(?:it |the function )?returns? ([A-Za-z_]\w*)\s*([+-])\s*(\d{1,9})[.]?",
        normalize(answer),
        re.I,
    )
    r = ranges[0]["ref"]
    if not match or not r["path"].endswith(".py") or len(r["quote"]) > 5000:
        return
    try:
        module = ast.parse(textwrap.dedent(r["quote"]))
        if len(module.body) != 1:
            return
        fn = module.body[0]
        if not isinstance(fn, ast.FunctionDef) or fn.decorator_list or len(fn.body) != 1:
            return
        if not uid.endswith(f":{fn.name}@{r['start_line']}") or not re.search(
            r"(?<!\w)" + re.escape(fn.name) + r"(?!\w)", question
        ):
            return
        if (
            len(fn.args.args) != 1
            or fn.args.args[0].arg != match[1]
            or not isinstance(fn.body[0], ast.Return)
        ):
            return
        node = fn.body[0].value
        if not (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, (ast.Add, ast.Sub))
            and isinstance(node.left, ast.Name)
            and node.left.id == match[1]
            and isinstance(node.right, ast.Constant)
            and type(node.right.value) is int
        ):
            return
        stated = int(match[2] + match[3])
        if expr(node, 0, match[1]) != stated:
            c = Chunk(r["repo"], r["path"], r["start_line"], r["end_line"], "", r["quote"], (), ())
            return Finding(
                "contradicted",
                answer,
                c,
                r["quote"].splitlines()[-1].strip(),
                "single returned integer offset disagrees at zero",
                (c,),
            )
    except (SyntaxError, TypeError, ValueError, RecursionError):
        return


def observation(f, question, answer, ledger, hybrid=None):
    """Pick a line inside the inspected ranges, preserving exact source coordinates."""
    if not f or not f.chunk or f.label not in ("supported", "partial", "contradicted", "proposal"):
        return None
    g = (hybrid or {}).get("grade10") or {}
    if g.get("reason") == "closed source contract" and g.get("contract"):
        proof = g["contract"]
        root = hybrid["selection"]["ranges"][0]["ref"]

        # Show the failing case first. Retain the complete inspected ranges too.
        def mismatch(item):
            return proof["expected"][item["index"]] != item["value"]

        for item in sorted(proof["observed"], key=mismatch, reverse=True):
            for offset in reversed(proof["paths"][item["index"]]):
                line = root["start_line"] + offset - 1
                raw_line = root["quote"].splitlines()[offset - 1]
                s = short(raw_line, 160)
                # A single-line citation must hash that complete line, including
                # indentation, even when its display quote is shortened.
                ref = dict(root, start_line=line, end_line=line, quote=s,
                           range_sha256=source_digest(raw_line))
                if s.startswith("return") and clean(s) and ledger.permits(ref):
                    return ref
    at, qt = set(words(answer)), set(words(question))
    options = []
    for c in f.inspected or (f.chunk,):
        lines = ledger.sources.get((c.repo, c.path), {})
        for n in range(c.start, min(c.start + 450, c.end + 1)):
            s = lines.get(n, "").strip()
            if (
                not clean(s)
                or SENSITIVE.search(s)
                or len(s) < 3
                or re.match(
                    r"^(?:#|//|/\*|\* |@|(?:async )?(?:def|class|import|from|function|interface)\b|[{}]|['\x22]{3})",
                    s,
                )
            ):
                continue
            terms = set(words(s))
            effect = bool(
                re.search(
                    r"\b(?:return|yield|raise|throw|break|continue|await)\b|(?:\.\w+|\b\w+)\(|\s[+-]?=\s",
                    s,
                )
            )
            guard = bool(re.search(r"\b(?:if|elif|unless|while|case|except)\b", s))
            if not (guard or effect or terms & at):
                continue
            ref = dict(c.ref, start_line=n, end_line=n, quote=short(s, 160))
            if ledger.permits(ref):
                score = (
                    bool(f.witness and s == f.witness.strip()),
                    len(terms & at),
                    effect,
                    guard,
                    len(terms & qt),
                )
                options.append((score, ref))
    return max(options, key=lambda item: item[0])[1] if options else None


def patch_claim(system, card, answer, status):
    """A concrete patch claim is one signal, never evidence of identity by itself."""
    c = card["chunk"]
    if (
        not c
        or card["area"] != "ownership"
        or status in ("contradicted", "irrelevant", "proposal")
    ):
        return None
    patch = system.facts.get(c.key)
    sha = system.history.get(c.repo, {}).get(c.path)
    text = normalize(answer)
    if (
        not patch
        or not sha
        or not clean(text)
        or re.search(
            r"\b(?:if I|would|suppose|claim(?:ed)?|said|copied|pretend|didn't|did not|never|someone else|quoted?)\b",
            text,
            re.I,
        )
    ):
        return None
    line = normalize(patch["line"])
    if (
        line in card["question"]
        or len(set(words(line))) < 2
        or re.match(r"^(?:def |class |function |(?:async )?def )", line)
    ):
        return None
    part = re.search(
        r"\bI (?:personally )?"
        + patch["direction"]
        + r"\s+(?:the line )?[\x60\x22']?"
        + re.escape(line)
        + r"(?!\w)",
        text,
        re.I,
    )
    if not part or line not in part[0]:
        return None
    check = re.search(
        r"\b(?:tested|checked|asserted|confirmed|verified|reproduced)\b.{1,115}\b(?:returns?|returned|raises?|raised|expected|got|produced|failed|passed)\b.{1,75}",
        text,
        re.I,
    )
    if not check:
        return None
    # When a scalar test can be checked, do not count a false test account.
    if c.function and c.symbol:
        from .contracts10 import check_contract

        case = re.search(
            r"(?<!\w)"
            + re.escape(c.symbol)
            + r"\(([^()]+)\)\s+(?:returned|returns|produced)\s+(-?\d+|true|false|none)\b",
            check[0],
            re.I,
        )
        if case:
            f = c.function
            ref = dict(c.ref, start_line=f.start, end_line=f.end, quote="\n".join(f.lines))
            if not system.ledger.permits(ref):
                return None
            proof = check_contract(
                dict(
                    question=f"What does {c.symbol}({case[1]}) return?",
                    answer=case[2],
                    selection=dict(
                        ambiguous=False,
                        ranges=[dict(ref=ref, uid=f"{c.path}:{c.symbol}@{f.start}", kind="root")],
                    ),
                )
            )
            if proof and proof["label"] != "correct":
                return None
    return dict(commit=sha, path=c.path, quote=part[0], check=check[0])


def disclaims_project(answer):
    s = normalize(answer).strip(" .!")
    return bool(
        re.fullmatch(
            r"I (?:did not|didn['’]t|never) (?:write|build|implement|contribute to|work on) (?:any (?:part )?of )?(?:this|the) (?:project|repository)(?: at all)?",
            s,
            re.I,
        )
    )


def authorship(turns):
    backed = [t for t in turns if {"answer", "code"} <= {e["type"] for e in t["ev"]}]
    denied = [t for t in backed if t["denial"]]
    positive = [t for t in backed if t["patch"] and any(e["type"] == "commit" for e in t["ev"])]
    claims = [t for t in turns if t["personal_claim"] or t["contribution"] or t["patch"]]
    if len({normalize(t["q"]).casefold().rstrip(" .?!") for t in denied}) >= 2 and not claims:
        return "Not Author", denied
    explained = [
        t
        for t in backed
        if t["area"] != "ownership"
        and t["status"] == "supported"
        and (t["level"] or 0) >= 2
        and any(p["patch"]["path"] == t["source_path"] for p in positive)
    ]
    if (
        not denied
        and explained
        and not any(t["status"] == "contradicted" or t["disputed"] for t in turns)
        and all(
            len({t["patch"][k] for t in positive}) >= 2
            for k in ("path", "commit", "quote", "check")
        )
    ):
        return "Author", positive + explained
    return "Inconclusive", turns


def level_for(card, text, status, level, seen, patch):
    if card["area"] == "ownership":
        return 1 if patch else None
    if not level:
        return None
    if card["req"] and not card.get("linked_topic"):
        req = card["req"]
        topic = tags(req.partition(":")[0])
        if not (topic & tags(text) or len(tags(req) & tags(text)) >= 2):
            return None
    if level == 4:
        # A hypothetical must name a relevant mechanism and a measurable consequence.
        c = card.get("chunk")
        if (
            not c
            or not (tags(text) & (tags(c.text) | tags(c.label)))
            or not re.search(
                r"\b(?:latency|time|slower|faster|error|fail|memory|cost|loss|throughput|duplicate|capacity|bounds?|accuracy|space|overhead|risk|preserve)\w*",
                text,
                re.I,
            )
        ):
            return None
    if status == "partial":
        return 1
    if status == "supported":
        if re.fullmatch(
            r"\s*(?:it\s+)?(?:returns?\s+)?(?:-?\d+(?:\.\d+)?|none|true|false)[.!]?\s*", text, re.I
        ):
            return 1
        if level == 3 and not (ACTION.search(text) and REASON.search(text)):
            return 2 if seen and ACTION.search(text) else 1
        if level == 1 and seen and ACTION.search(text) and ACTION.search(seen["quote"]):
            return 2
    return level


def turn_audit(hybrid, findings):
    h = hybrid or {}
    g = h.get("grade10") or {}
    s = g.get("signals") or {}
    # Deliberately exclude durations, process IDs and cache hits from public output.
    return str(
        dict(
            arm=(h.get("decision") or {}).get("arm", "fallback"),
            checks=[(f.label, f.raw) for f in findings][:5],
            reason=(h.get("decision") or {}).get("reason", "static assessment"),
            agreement={
                k: s[k] for k in ("matched", "required", "scope", "votes", "claims") if k in s
            },
            contract=(g.get("contract") or {}).get("label"),
        )
    )[:1000]


def explain(system):
    def row(name, raw, threshold, verdict, source):
        return dict(
            name=name, raw_value=str(raw), threshold=threshold, verdict=verdict, source=source
        )

    turns = system.turns
    yield row(
        "Planner",
        [t["kind"] for t in turns],
        "10 turns overall, at most two nonconsecutive clarification probes when core and must-have slots remain",
        "reserve must-haves, rotate projects and cover available AI-only areas before early probes",
        "Kit turn limit. Probe budget reserves at least eight ordinary questions.",
    )
    yield row(
        "Requirement association",
        [(t["kind"], t["req"]) for t in turns],
        "unique topic, two terms with a heading, or three content terms. Exact function heading and call also count. Other scores require a topic or two shared terms in the answer",
        "specific requirement or unassigned",
        "Prevent credit from ambiguous interviewer overrides",
    )
    yield row(
        "Contradictions",
        [i for i, t in enumerate(turns, 1) if t["disputed"]],
        "opposite judgments on identical question and cited line",
        "exclude disputed turns from levels",
        "Retain conflicting accounts for interviewer review",
    )
    yield row(
        "Rank order",
        [(r, k) for r, k in system.req],
        "descending supported must-have count, sum of must levels, ownership (1, 0, -1), nice levels, understanding plus design",
        "only levels with code and answer evidence. ID orders exact ties",
        "Job priorities and evidence rubric",
    )
    for i, turn in enumerate(turns, 1):
        yield row(
            f"Turn {i} checks",
            turn["audit"],
            "Reader agreement checks compare three judgments, require source-supported claims, use two corroborating votes or stricter unanimity on recovery. Closed contracts check exact outcomes.",
            turn["status"],
            "Phase 10 graded replay on exposed cases. No probability calibration",
        )
