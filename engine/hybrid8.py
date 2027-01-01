"""Selective correction of Phase 5. All label changes pass through a recorded decision."""

import os, re, time, ast
from .outcome import Grader as Baseline
from .assessment import LABEL, summarize
from .balanced import choose
from .ground8 import digest, retrieve, validate
from .semantic8 import components, examine, propose
from .verify8 import certificate_mini, verify
from .challenge8 import challenge, targeted
from .order8 import ordered_fallback
from .judge import Finding
from .evidence import Chunk

INVERSE = {y: x for x, y in LABEL.items()}
TECH = {"correct", "partially_correct", "incorrect", "unsupported"}


def prepare(repo, files, index, q, answer, refs, ledger=None, manifest=None, material=None):
    start = time.perf_counter()
    try:
        m = material or retrieve(repo, files, index, q)
        errors = validate(repo, files, m, refs, ledger, manifest)
        v = verify(m, files, index, q, answer)
        focus = challenge(m, q, answer, v)
        if m["links"]:
            v["ordered_fallback"] = ordered_fallback(m, answer)
        if not m["primary"] and not m["issues"] and any(r.get("type") == "code" for r in refs):
            # A valid inherited range is sufficient when the Python reader has no target.
            errors = [x for x in errors if x != "missing or inconsistent selected source"]
    except (
        TypeError,
        KeyError,
        IndexError,
        ValueError,
        SyntaxError,
        RecursionError,
        OverflowError,
    ) as e:
        m = dict(
            code="",
            primary=[],
            extension=[],
            links=[],
            symbol=None,
            eligible=False,
            issues=["analysis unavailable: " + type(e).__name__],
        )
        v = verify(m, files, index, q, answer)
        errors = []
        focus = None
    plan = components(q)
    plan["relevant_source"] = [
        dict(
            kind=x["kind"],
            line=x["start_line"],
            scope=x["function"],
            behavior=x["source"].strip()[:220],
        )
        for x in v["facts"]
    ]
    plan["exception_paths"] = [
        dict(scope=x["function"], exception=x["exception"], guards=x["guards"])
        for x in v["paths"]
        if x["kind"] == "explicit raise"
    ]
    return dict(
        evidence=m,
        checks=v,
        question_plan=plan,
        errors=errors,
        risk=focus,
        verification_seconds=time.perf_counter() - start,
    )


def limited_to_one(v):
    # An explicit typed scope and its local success/failure complement. Any
    # unresolved separate assertion blocks this limited-coverage diagnosis.
    if len(v["typed"]) < 2 or len(v["supported"]) != 1:
        return False
    other = [c for c in v["claims"] if c["state"] != "SUPPORTED"]
    return all(
        re.fullmatch(
            r"(?:it )?(?:returns?|gives?|yields?) (?:false|true|none) (?:on|upon|for) (?:a )?(?:failure|error|success)\.?",
            x["text"],
            re.I,
        )
        for x in other
    )


def attributed(v, m, answer):
    """Check explicitly typed exception outcomes against separate conditional origins.
    This supports the semantic coverage audit, never proves a conflict."""
    if not m["links"]:
        return False
    raised = [
        p for p in v["paths"] if p["kind"] == "explicit raise" and not p["handlers"] and p["guards"]
    ]
    direct = [p for p in raised if not p["via"]]
    downstream = [p for p in raised if p["via"] and p["via"][0].get("lookup")]
    if len(direct) != 1 or len(downstream) != 1:
        return False
    if direct[0]["exception"] == downstream[0]["exception"]:
        return False
    if len(v["claims"]) < 3:
        return False
    seen = set()
    for row in v["claims"]:
        t = row["text"]
        exceptions = re.findall(r"\b[A-Z]\w*(?:Error|Exception)\b", t)
        if not exceptions:
            continue
        if len(exceptions) != 1 or re.search(
            r"\b(?:never|not|no exception|instead of|doesn.t)\b", t, re.I
        ):
            return False
        key = exceptions[0]
        lookup = bool(
            re.search(
                r"\b(?:unknown|invalid|absent|unrecognized|missing|unregistered|bad)\s+(?:\w+\s+)?(?:name|key|entry|identifier|lookup|input)\b",
                t,
                re.I,
            )
        )
        if key == direct[0]["exception"] and lookup:
            seen.add("lookup")
        elif (
            key == downstream[0]["exception"]
            and not lookup
            and re.search(
                r"\b(neither|unavailable|no usable|fail\w*|cannot|no valid|no suitable)\b", t, re.I
            )
        ):
            seen.add("called")
        else:
            return False
    return len(seen) == 2


def decide(arm, q, answer, baseline, probe, prepared, audit=None):
    if arm not in ("H0", "H1", "H2", "H3", "H4", "H3a"):
        raise ValueError("invalid arm")
    p = prepared
    v = p["checks"]
    m = p["evidence"]
    votes = probe.get("votes", [])
    base_model = choose(votes, 0.99)
    audit = audit or {"state": "not selected"}
    trace = dict(
        arm=arm,
        base=baseline,
        primary=base_model,
        rubric_orders=votes,
        prior=probe.get("prior"),
        reason="retained Phase 5 decision",
        label=baseline,
        veto=False,
        reviewed=False,
        change=False,
        coverage=audit,
    )

    def finish(y, why):
        trace.update(reason=why, label=y, change=y != baseline)
        return trace

    if arm == "H0":
        return trace
    if baseline not in TECH:
        return finish(baseline, "nontechnical classification retained")
    if arm in ("H1", "H4") and p["errors"] and baseline == "correct":
        return finish("unsupported", "unverified citation or snapshot: " + ", ".join(p["errors"]))
    if p["errors"] or not m["eligible"]:
        return finish(
            baseline, "no reliable Python verification available, original grade retained"
        )
    if arm == "H1":
        return finish(baseline, "checked source fingerprints and citations, no scoring restriction")
    if arm in ("H2", "H4"):
        trace["reviewed"] = True
        if v["conflicts"]:
            trace["veto"] = baseline == "correct"
            only_extra = all(v["claims"][i].get("addition") for i in v["conflicts"])
            if only_extra and arm == "H4" and baseline in ("correct", "partially_correct"):
                return finish(
                    "partially_correct",
                    "separate false addition with a concrete counterexample, retain supported core",
                )
            return finish(
                "incorrect", "explicit material assertion conflicts with a source witness"
            )
    if arm == "H2":
        return finish(baseline, "no direct contradiction, unknown claims do not veto")
    if arm == "H3a":
        if baseline == "correct" and audit.get("proposed") in ("partially_correct", "incorrect"):
            return finish(audit["proposed"], "exploratory unfiltered structured model pass")
        return trace
    if not propose(baseline, votes) or not votes:
        return finish(baseline, "outside targeted semantic audit, no verified conflict")
    if (
        arm == "H4"
        and base_model == "supported"
        and baseline == "partially_correct"
        and certificate_mini(v, m, q, answer)
    ):
        return finish(
            "correct",
            "both primary orders and complete pure transformation with explicit preservation invariant",
        )
    risk = p["risk"]
    if risk and risk["kind"] == "typed" and limited_to_one(v) and baseline == "correct":
        return finish(
            "partially_correct",
            "the response explicitly scopes its only operation and failure outcome to one of multiple requested input types",
        )
    if audit.get("state") != "measured":
        return finish(baseline, "audit unavailable: " + audit["state"] + ", keep original decision")
    prediction = audit["proposed"]
    confidence = audit.get("minimum_confidence") or 0
    if (
        risk
        and risk["kind"] == "path"
        and audit.get("targeted")
        and prediction == "correct"
        and (confidence >= 0.90 or (confidence > 0.5 and v.get("ordered_fallback")))
        and attributed(v, m, answer)
    ):
        if not re.search(r"\b(?:additionally|also|furthermore|as well)\b", answer, re.I):
            return finish(
                "correct",
                "targeted model confirmed coverage after dispatch expansion with independently scoped exception origins",
            )
    if baseline == "correct":
        if prediction == "partially_correct" and confidence >= 0.99:
            return finish(
                "partially_correct",
                "high-confidence model coverage assessment found an omission or unsupported detail",
            )
        # A single tagged extra is not a contradiction. Demand a separate asserted proposition.
        if (
            audit.get("extra") in ("false", "unsupported")
            and len(v["claims"]) > 1
            and re.search(r"\b(?:also|additionally|furthermore|in addition)\b", answer, re.I)
        ):
            return finish(
                "partially_correct", "semantic audit flagged a separate unverified assertion"
            )
    return finish(
        baseline,
        "no verified conflict or confident coverage correction, unresolved claims preserved",
    )


class Grader(Baseline):
    def __init__(self, system, repos):
        super().__init__(system, repos)
        self.arm = os.getenv("INTERVIEW_HYBRID_ARM", "H4")
        self.manifests = {
            k: {p: digest(v) for p, v in f.items()} for k, f in self.snapshots.items()
        }
        self.last_hybrid = None

    def review(self, card, answer, findings):
        t = time.monotonic()
        deadline = min(t + 18, getattr(self, "record_deadline", t + 18))
        self.last_hybrid = None
        original = super().review(card, answer, findings)
        baseline = LABEL[original.label if original else summarize(findings)]
        q = card["question"]
        repo = card.get("repo")
        prior = [original] if original else findings
        refs = [c.ref for f in prior if f.chunk for c in (f.inspected or (f.chunk,))]
        pre = time.monotonic() - t
        p = prepare(
            repo,
            self.snapshots.get(repo, {}),
            self.paths.get(repo, {}),
            q,
            answer,
            refs,
            self.system.ledger,
            self.manifests.get(repo),
        )
        audit = None
        if (
            self.arm in ("H3", "H4")
            and p["evidence"]["eligible"]
            and not p["errors"]
            and self.last_probe.get("votes")
            and propose(baseline, self.last_probe.get("votes", []))
        ):
            server = self.reader[0] if self.reader else None
            if p["risk"]:
                audit = targeted(server, p["evidence"], q, answer, p["risk"], deadline)
            else:
                audit = examine(server, p["evidence"], q, answer, deadline)
        decision = decide(self.arm, q, answer, baseline, self.last_probe, p, audit)
        self.last_hybrid = dict(
            question=q,
            answer=answer,
            repo=repo,
            primary_seconds=pre,
            refs=refs,
            decision=decision,
            **p,
        )
        if not decision["change"]:
            return original
        if decision["label"] == "unsupported":
            return Finding("insufficient", answer, None, "", decision["reason"])
        chunks = []
        for fact in p["evidence"]["primary"] + p["evidence"]["extension"]:
            path = fact["path"]
            a, b = fact["start_line"], fact["end_line"]
            chunk = Chunk(repo, path, a, b, "", fact["quote"], (), ())
            self.system.ledger.sources.setdefault((repo, path), {}).update(
                enumerate(chunk.text.splitlines(), a)
            )
            if not self.system.ledger.permits(dict(chunk.ref, quote=chunk.text)):
                decision.update(
                    label="unsupported",
                    reason="ledger rejected the new evidence range",
                    change=baseline != "unsupported",
                )
                return Finding("insufficient", answer, None, "", decision["reason"])
            chunks.append(chunk)
        if not chunks:
            decision.update(
                label=baseline, reason="no complete source available for a change", change=False
            )
            return original
        witnesses = [
            w for c in p["checks"]["claims"] if c["state"] == "CONTRADICTED" for w in c["witnesses"]
        ]
        witness = (
            witnesses[0]["source"].strip() if witnesses else chunks[0].text.splitlines()[0].strip()
        )
        return Finding(
            INVERSE[decision["label"]],
            answer,
            chunks[0],
            witness,
            decision["reason"],
            tuple(chunks),
        )
