"""Opt-in proposition alignment. Keep the prior reader, provenance controls and deadline."""

from collections import OrderedDict
import hashlib
import time

from .phase9b import (
    Grader as Previous,
    FULL,
    WRONG,
    PART,
    ABSTAIN,
    INVERSE,
    Chunk,
    Finding,
    certify,
)
from .recovery9b import recover
from .points9c import desired, align, claims, scope, reverse


def policies(a, p):
    """Alternative policies use one set of observations. Only evidence is served."""
    base = a["arms"]["strict"]
    recovery = recover(dict(a, public_label=base, public_check="retained"))
    out = dict(strict=base, recovery=recovery)
    links = p["alignment"]["links"]
    states = [v["relation"] for v in links]
    aligned = bool(states) and all(v == "match" for v in states)
    refuted = "opposite" in states
    omission = "match" in states and "missing" in states and not refuted
    code = p["claims"]
    coverage = p["scope"]
    clean = code["status"] == "ok" and code["text"] == "accurate"
    incomplete = coverage["status"] == "ok" and coverage["text"] == "incomplete"
    negative = code["status"] == "ok" and code["text"] == "wrong"
    safe = a["allow"] and not (a["effect"] or a["conflict"])
    ready = bool(links) and all(
        p[k]["status"] == "ok" for k in ("desired", "scope", "claims", "alignment")
    )
    code_votes = [a[k]["label"] for k in ("direct", "reconciled")]
    votes = code_votes + [a["compare"]["label"]]
    decisions = [x["result"] for x in p["reverse"]["claims"]]
    checked = bool(decisions) and all(v == "true" for v in decisions)

    # An invented extra assertion can be outside the question's requested points.
    # Require support from source grading before using a match to restore credit.
    def pick(mode):
        if a["conflict"]:
            return WRONG
        if base == "irrelevant":
            return base
        if a["effect"]:
            return WRONG if base == WRONG else ABSTAIN
        if not ready or not safe:
            return ABSTAIN if base == FULL else base
        if mode == "scope_only":
            return PART if incomplete and base == FULL else base
        if mode == "points_only":
            if refuted:
                return WRONG
            if omission:
                return PART
            return FULL if aligned else ABSTAIN
        if mode != "no_reverse":
            if "false" in decisions and WRONG in votes:
                return WRONG
            if p["reverse"]["status"] != "ok":
                return ABSTAIN if base == FULL else base
        if refuted:
            if negative or WRONG in votes:
                return WRONG
            return ABSTAIN
        if omission:
            if negative and WRONG in code_votes:
                return WRONG
            if clean or incomplete or FULL in code_votes or PART in code_votes:
                return PART
            return ABSTAIN
        if aligned:
            if negative and WRONG in code_votes:
                return WRONG
            if mode != "no_reverse" and "false" in decisions:
                return ABSTAIN
            if recovery == FULL and not negative:
                return FULL
            if mode != "no_reverse" and checked and clean and FULL in code_votes:
                return FULL
            if mode == "permissive" and clean:
                return FULL
            if (
                clean
                and FULL in code_votes
                and votes.count(FULL) >= 2
                and (not incomplete or len(set(x["fragment"] for x in links)) >= 2)
            ):
                return FULL
            if base == WRONG and FULL in code_votes and clean:
                return ABSTAIN
        if base == FULL:
            return ABSTAIN
        return base

    for key in ["scope_only", "points_only", "permissive", "no_reverse", "evidence"]:
        out[key] = pick(key)
    return out


class Grader(Previous):
    def __init__(self, system, repos):
        super().__init__(system, repos)
        self.memo9c = OrderedDict()

    def review(self, card, answer, findings):
        started = time.monotonic()
        end = min(started + 18, getattr(self, "record_deadline", started + 18))
        prev = super().review(card, answer, findings)
        a = self.last_hybrid
        if not a or "reference" not in a:
            return prev
        srv = self.reader[0]
        q, repo, source, body = (
            a["question"],
            a["repo"],
            a["source"],
            a["technical_text"],
        )
        key = (repo, q, hashlib.sha256(source.encode()).hexdigest())
        cached = key in self.memo9c
        if cached:
            d = self.memo9c[key]
            self.memo9c.move_to_end(key)
        else:
            d = desired(srv, q, source, end)
            if d["points"]:
                self.memo9c[key] = d
                if len(self.memo9c) > 32:
                    self.memo9c.popitem(last=False)
        p = dict(
            desired=d,
            cached=cached,
            claims=claims(srv, q, source, body, end),
            reverse=reverse(srv, q, source, body, end),
            alignment=align(srv, q, body, d["points"], end),
            scope=scope(srv, q, body, end),
        )
        # Links must point back to the original answer, including after discourse clipping.
        for link in p["alignment"]["links"]:
            if link["quote"] and link["quote"] not in answer:
                p["alignment"].update(status="unverified span", links=[])
                break
        if any(c["quote"] not in answer for c in p["reverse"]["claims"]):
            p["reverse"].update(status="unverified span", claims=[])
        p["policies"] = policies(a, p)
        grade = p["policies"]["evidence"]
        old = a["decision"]
        a.update(
            points=p, prior_decision=old, assessment_seconds=time.monotonic() - started
        )
        reason = "Checked each requested result against candidate passages and source judgments"
        a["decision"] = dict(
            base=old["label"], arm="evidence", label=grade, reason=reason
        )
        if grade == old["label"]:
            return prev
        if grade in (ABSTAIN, "irrelevant"):
            return Finding(INVERSE[grade], answer, raw=reason)
        ledger = self.system.ledger
        chunks = []
        for v in a["selection"]["ranges"]:
            r = v["ref"]
            if not certify(repo, self.paths[repo].files, r, ledger):
                return Finding("insufficient", answer, raw="source verification failed")
            c = Chunk(
                repo, r["path"], r["start_line"], r["end_line"], "", r["quote"], (), ()
            )
            ledger.sources.setdefault((repo, c.path), {}).update(
                enumerate(c.text.splitlines(), c.start)
            )
            if not ledger.permits(dict(c.ref, quote=c.text)):
                return Finding("insufficient", answer, raw="invalid reference")
            chunks.append(c)
        if not chunks:
            return Finding("insufficient", answer, raw="no cited range")
        witness = next(
            (s.strip() for s in chunks[0].text.splitlines() if s.strip()), ""
        )
        return Finding(
            INVERSE[grade], answer, chunks[0], witness[:180], reason, tuple(chunks)
        )
