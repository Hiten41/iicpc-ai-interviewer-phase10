"""Opt-in comparison of code-first assessment with question-first reference matching."""

import time, re, hashlib, os
from collections import OrderedDict
from .phase9 import Grader as P5, inspect, perspective, parse, INVERSE
from .reader9b import prefix, reference, assess, match, valid_reference
from .assessment import summarize, LABEL
from .outcome import EFFECTS
from .judge import Finding
from .evidence import Chunk
from .ground8 import certify

FULL = "correct"
WRONG = "incorrect"
PART = "partially_correct"
ABSTAIN = "unsupported"
POLICIES = ("direct", "reference_only", "reconciled", "majority", "dual", "strict")


def combine(a, b, c, mode):
    """a and c see the source. The blind semantic comparison b can never authorize credit alone."""
    if mode == "direct":
        return a or ABSTAIN
    if mode == "reference_only":
        return b or ABSTAIN
    if mode == "reconciled":
        return c or ABSTAIN
    if mode not in POLICIES:
        raise ValueError(mode)
    votes = (a, b, c)
    if votes.count(WRONG) >= 2:
        return WRONG
    if votes.count("irrelevant") >= 2:
        return "irrelevant"
    if votes.count(FULL) == 3:
        return FULL
    if mode == "dual" and a == c == FULL and b != WRONG:
        return FULL
    if mode == "majority" and votes.count(FULL) >= 2:
        return FULL
    if votes.count(PART) >= 2 or (
        PART in (a, c) and FULL in votes and WRONG not in votes
    ):
        return PART
    # An uncertain source or conflicting interpretation is never itself a contradiction.
    return ABSTAIN


def gate(label, allow, conflict, effect):
    if conflict:
        return WRONG
    if label == FULL and (not allow or effect):
        return ABSTAIN
    return label


def clipped(answer, frames):
    """Omit a separate suggestion, or a linked rejected sentence. Keep a current assertion."""
    body = perspective(answer, frames)
    if body != answer:
        return body
    kept = list(
        dict.fromkeys(
            f["original"]
            for f in frames
            if f["status"] not in ("proposed", "retraction", "retracted")
        )
    )
    if (
        kept
        and any(f["retracted"] or f["status"] == "proposed" for f in frames)
        and any(f["asserted"] for f in frames)
    ):
        return " ".join(kept)
    return answer


class Grader(P5):
    def __init__(self, system, repos):
        super().__init__(system, repos)
        self.memo = OrderedDict()
        self.policy9b = os.getenv("INTERVIEW_9B_POLICY", "strict")
        if self.policy9b not in ("strict", "dual", "majority"):
            raise ValueError("unknown 9b policy")

    def review(self, card, answer, findings):
        start = time.monotonic()
        end = min(start + 18, getattr(self, "record_deadline", start + 18))
        self.last_hybrid = None
        repo = card.get("repo")
        if not repo and len(self.paths) == 1:
            repo = next(iter(self.paths))
        q = card["question"]
        # Preserve legacy behavior outside the profiled path, including the CPU-only fallback.
        if (
            not self.reader
            or self.reader[1]["device"] != "t4"
            or repo not in self.paths
            or len(answer) > 700
            or len(q) > 600
            or card.get("area") == "ownership"
            or not answer.strip()
        ):
            return super().review(card, answer, findings)
        idx = self.paths[repo]
        docs, selection = idx.bundle(q)
        if not docs or not idx.select(q):
            return super().review(card, answer, findings)
        frames = parse(answer)
        body = clipped(answer, frames)
        if (
            not body
            or all(f["status"] in ("proposed", "hypothetical") for f in frames)
            or re.match(
                r"^\s*(?:i|we)\s+(?:implemented|wrote|built|authored)\b", answer, re.I
            )
        ):
            return super().review(card, answer, findings)
        ledger = self.system.ledger
        refs = [x["ref"] for x in selection["ranges"]]
        if not all(certify(repo, idx.files, x, ledger) for x in refs):
            return Finding("insufficient", answer, raw="source integrity failure")
        _, checks = inspect(idx, q, body, refs, ledger, self.manifests[repo], frames)
        code = "\n".join(d["code"] for d in docs)
        p = prefix(code, q)
        srv = self.reader[0]
        key = (repo, q, hashlib.sha256(p.encode()).hexdigest())
        cached = key in self.memo
        if cached:
            ref = self.memo[key]
            self.memo.move_to_end(key)
        else:
            ref = reference(srv, p, end)
            if valid_reference(ref):
                self.memo[key] = ref
                if len(self.memo) > 32:
                    self.memo.popitem(last=False)
        direct = assess(srv, p, end, body)
        reconciled = assess(srv, p, end, body, ref)
        blind = match(srv, q, end, body, ref)
        effect = any(
            re.search(claim, body, re.I) and not re.search(witness, code, re.I)
            for claim, witness in EFFECTS
        )
        conflict = bool(checks["checks"]["conflicts"])
        allow = (
            not checks["errors"]
            and docs[0]["kind"] != "region"
            and checks["evidence"]["eligible"]
            and valid_reference(ref)
            and any(f["asserted"] for f in frames)
            and all(x["status"] == "ok" for x in (direct, reconciled, blind))
        )
        labels = [x["label"] for x in (direct, blind, reconciled)]
        raw = {mode: combine(*labels, mode) for mode in POLICIES}
        decisions = {
            k: (
                gate(v, allow, conflict, effect)
                if k in ("dual", "majority", "strict")
                else v
            )
            for k, v in raw.items()
        }
        grade = decisions[self.policy9b]
        reason = "Local source comparison and independent answer check"
        self.last_hybrid = dict(
            question=q,
            answer=answer,
            repo=repo,
            technical_text=body,
            frames=frames,
            source=code,
            selection=selection,
            reference=ref,
            cached=cached,
            direct=direct,
            compare=blind,
            reconciled=reconciled,
            risks=checks["errors"],
            allow=allow,
            conflict=conflict,
            effect=effect,
            raw=raw,
            arms=decisions,
            decision=dict(
                base=LABEL[summarize(findings)],
                label=grade,
                reason=reason,
                arm=self.policy9b,
            ),
            assessment_seconds=time.monotonic() - start,
        )
        if grade in ("unsupported", "irrelevant"):
            return Finding(INVERSE[grade], answer, raw=reason)
        chunks = []
        for r in refs:
            c = Chunk(
                repo, r["path"], r["start_line"], r["end_line"], "", r["quote"], (), ()
            )
            ledger.sources.setdefault((repo, c.path), {}).update(
                enumerate(c.text.splitlines(), c.start)
            )
            if not ledger.permits(dict(c.ref, quote=c.text)):
                return Finding(
                    "insufficient", answer, raw="failed public evidence check"
                )
            chunks.append(c)
        source = next((s.strip() for s in chunks[0].text.splitlines() if s.strip()), "")
        return Finding(
            INVERSE[grade], answer, chunks[0], source[:180], reason, tuple(chunks)
        )
