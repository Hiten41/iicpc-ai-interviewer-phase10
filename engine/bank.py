"""Construct inspectable items from actual predicates and unambiguous local import bindings."""

import re
from collections import defaultdict

from .evidence import clean, short


def import_edges(chunks):
    """Direct from-import calls only; absence of an edge means unresolved."""
    modules = defaultdict(list)
    imports = defaultdict(dict)
    for c in chunks:
        if not c.path.endswith(".py"):
            continue
        module = c.path[:-3].replace("/", ".")
        if c.symbol:
            modules[(c.repo, module, c.symbol)].append(c)
        for line in c.text.splitlines():
            m = re.fullmatch(r"from ([.\w]+) import (\w+)(?: as (\w+))?", line.strip())
            if not m:
                continue
            name = m[1]
            if name.startswith("."):
                levels = len(name) - len(name.lstrip("."))
                name = ".".join([*module.split(".")[:-levels], name.lstrip(".")]).rstrip(".")
            imports[(c.repo, c.path)][m[3] or m[2]] = (name, m[2])
    edges = {}
    for c in chunks:
        for call in c.links:
            binding = imports[(c.repo, c.path)].get(call)
            if binding and re.search(r"(?<![\w.])" + re.escape(call) + r"\s*\(", c.text):
                targets = modules[(c.repo, *binding)]
                if targets and len({t.path for t in targets}) == 1 and targets[0].path != c.path:
                    edges[c.key] = targets[0]
                    break
    return edges


def decision_cards(project, pool, edges):
    cards = []
    seen = set()
    for c in sorted(pool, key=lambda c: not any(x.startswith("When ") for x in c.facts)):
        if not c.symbol or not clean(c.symbol):
            continue
        observed = next((x for x in c.facts if x.startswith("When ") and ", the code " in x), None)
        if observed and c.path not in seen and not any(x in observed for x in ('"', "'", "#")):
            cond, outcome = observed[5:].split(", the code ", 1)
            cards.append(
                dict(
                    area="understanding",
                    project=project,
                    repo=c.repo,
                    question=f"In {c.label} at {c.path}, what happens when {cond}, and how would you test that path?",
                    reason="The branch and its first operation appear together in the cited lines.",
                    evidence=[c.ref],
                    chunk=c,
                    req=None,
                    kind="branch",
                    difficulty="execution trace",
                    expected=[cond, outcome],
                    alternatives=["show a minimal failing input"],
                    misconceptions=["reversing the predicate"],
                    follow_up="What changes on the other path?",
                )
            )
            seen.add(c.path)
        guard = re.search(
            r"(?m)^\s*(?:if|while)\s*\(?([^\n{};]{2,85}?)(?:\)\s*\{|:\s*$|\s*\{)", c.text
        )
        if guard and c.path not in seen:
            expr = short(guard[1], 85)
            if (
                expr.strip(" ()").lower() in {"true", "false", "0", "1"}
                or not clean(expr)
                or any(s in expr for s in ('"', "'", "//", "#"))
            ):
                continue
            seen.add(c.path)
            q = f"In {c.label} at {c.path}, which two inputs would make the condition \u2018{expr}\u2019 take different paths, and how could a caller tell?"
            cards.append(
                dict(
                    area="design_reasoning",
                    project=project,
                    repo=c.repo,
                    question=q,
                    reason="This predicate occurs in the cited code. Ask for a distinguishing input and observable outcome.",
                    evidence=[c.ref],
                    chunk=c,
                    req=None,
                    kind="branch",
                    difficulty="boundary reasoning",
                    expected=[
                        "two inputs that differ at the predicate",
                        "caller-observable outcome",
                    ],
                    alternatives=["a minimal counterexample or a regression test"],
                    misconceptions=["confusing a guard with its consequence"],
                    follow_up="Which input puts the decision exactly on its boundary?",
                )
            )
        other = edges.get(c.key)
        if other and not any(x["kind"] == "resolved_call" for x in cards):
            cards.append(
                dict(
                    area="understanding",
                    project=project,
                    repo=c.repo,
                    question=f"How does the call from {c.label} in {c.path} use the result or side effects of {other.label} in {other.path}?",
                    reason="A local import binding and a direct call identify both ends.",
                    evidence=[c.ref, other.ref],
                    chunk=c,
                    req=None,
                    kind="resolved_call",
                    difficulty="execution trace",
                    expected=["callee behavior", "caller use"],
                    alternatives=["a concrete example trace"],
                    misconceptions=["assuming a returned result is consumed"],
                    follow_up="How would a failure propagate?",
                )
            )
        if len(cards) >= 4:
            break
    return cards


def choose(cards, turns, planner, mode):
    if len(turns) >= 10 or not cards:
        return None
    used = {t["q"] for t in turns}
    remaining = [c for c in cards if c["question"] not in used]
    if not remaining:
        return None
    if mode == "ai_only" and len(turns) >= 4 and all(not t["has_content"] for t in turns[-4:]):
        return None

    def skill(c):
        return (c["project"], c["area"], c.get("req"))

    def priority(card):
        matching = [t for t in turns if skill(t) == skill(card)]
        others = [t for t in turns if t["area"] == card["area"] and t.get("req") == card.get("req")]
        conflict = any(t["status"] == "contradicted" for t in matching)
        resolved = any(t["level"] is not None for t in matching)
        refpaths = {e.get("path") for e in card["evidence"] if e.get("path")}
        repeats = sum(bool(refpaths & {e.get("path") for e in t["ev"]}) for t in matching)
        if planner == "contradiction":
            unresolved = any(
                t["status"] in {"contradicted", "partial"}
                and t["project"] == card["project"]
                and t.get("source_path") in refpaths
                for t in turns[-2:]
            )
            return (not unresolved, resolved, len(matching), repeats, len(others))
        return (
            resolved if planner == "uncertainty_v2" else bool(matching),
            not conflict if planner == "uncertainty_v2" else len(others),
            len(matching),
            len(others),
            repeats,
            card["kind"] not in {"branch", "resolved_call"},
        )

    return min(remaining, key=priority)
