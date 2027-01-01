"""Opt-in semantic reader with one question-first source selection per turn."""

import os, re, copy, time
from .search9 import Search
from .discourse9 import parse, filter_claims
from .hybrid8 import Grader as Hybrid, Baseline, prepare, decide, INVERSE
from .assessment import LABEL, summarize
from .ground8 import validate, retrieve
from .semantic8 import components, examine, propose
from .challenge8 import targeted
from .ondemand import SKIP
from .judge import Finding
from .evidence import Chunk


def material(index, q):
    docs, meta = index.bundle(q)
    if not index.select(q):
        return dict(
            code="",
            primary=[],
            extension=[],
            links=[],
            issues=[],
            symbol=None,
            eligible=False,
        )
    named = docs[0]
    m = dict(
        code="\n".join(d["code"] for d in docs),
        primary=[x["ref"] for x in meta["ranges"]],
        extension=[],
        links=[],
        symbol=named["name"],
        issues=[],
        eligible=True,
    )
    if (
        named["kind"] == "function"
        and not named["decorators"]
        and all(d["kind"] == "function" for d in docs)
    ):
        try:
            prior = retrieve(index.repo, index.files, index, q)
            if prior["eligible"]:
                m = prior
        except (
            SyntaxError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            IndexError,
            RecursionError,
        ):
            pass
    return m


def inspect(index, q, answer, refs, ledger, manifest, frames):
    then = time.monotonic()
    m = material(index, q)
    docs, meta = index.bundle(q)
    if not docs or (docs[0]["kind"] == "function" and not docs[0]["decorators"]):
        p = prepare(
            index.repo, index.files, index, q, answer, refs, ledger, manifest, m
        )
    else:
        # A class or nested range is usable by the semantic reader. It is not a top-level proof.
        checks = dict(
            claims=[
                dict(
                    text=f["text"],
                    state="UNKNOWN",
                    witnesses=[],
                    reason="outside proof scope",
                )
                for f in frames
            ],
            facts=[],
            paths=[],
            issues=["non-module function"],
            supported=[],
            conflicts=[],
            typed=[],
            controlled=False,
        )
        p = dict(
            evidence=m,
            checks=checks,
            risk=None,
            question_plan=components(q),
            errors=validate(index.repo, index.files, m, refs, ledger, manifest),
        )
    raw = copy.deepcopy(p)
    allow = bool(
        docs
        and not meta["ambiguous"]
        and docs[0]["kind"] == "function"
        and not docs[0]["decorators"]
        and m["eligible"]
        and not p["errors"]
    )
    filter_claims(p["checks"], frames, allow)
    p["verification_seconds"] = time.monotonic() - then
    return raw, p


def perspective(answer, frames):
    # Drop a separate proposed modification only when a current factual clause survives.
    partial = any(x["status"] == "proposed" for x in frames)
    own = [x for x in frames if x["asserted"] and x["operation"] and not x["retracted"]]
    if partial and own and SKIP.search(answer):
        exclude = {x["clause"] for x in frames if x["status"] == "proposed"}
        kept = " ".join(
            dict.fromkeys(x["original"] for x in frames if x["clause"] not in exclude)
        )
        if kept and not SKIP.search(kept):
            return kept
    return answer


class Grader(Hybrid):
    def __init__(self, system, repos):
        started = time.monotonic()
        super().__init__(system, repos)
        self.arm = os.environ.get("INTERVIEW_PHASE9_ARM", "P5")
        if self.arm not in ("P2", "P3", "P4", "P5"):
            raise ValueError("unknown Phase 9 arm")
        self.paths = {
            name: Search(name, files, self.paths[name], deadline=started + 280)
            for name, files in self.snapshots.items()
        }

    def review(self, card, answer, findings):
        t = time.monotonic()
        end = min(t + 18, getattr(self, "record_deadline", t + 18))
        self.last_hybrid = None
        repo = card.get("repo")
        q = card["question"]
        if repo not in self.paths and len(self.paths) == 1:
            repo = next(iter(self.paths))
            card = dict(card, repo=repo)
        if repo not in self.paths:
            self.last_hybrid = dict(
                question=q,
                answer=answer,
                repo=repo,
                reason="unresolved repository",
                decision=dict(label="unsupported", reason="unresolved repository", arm="abstain"),
                attribution=parse(answer),
            )
            return None
        idx = self.paths[repo]
        docs, meta = idx.bundle(q)
        frames = parse(answer)
        technical = perspective(answer, frames)
        mixed = technical != answer
        # P2 and P3 preserve the original reader's full-answer SKIP policy.
        before = LABEL[summarize(findings)]
        use = technical if self.arm in ("P4", "P5") else answer
        read_at = time.monotonic()
        original = Baseline.review(self, card, use, findings)
        primary_time = time.monotonic() - read_at
        base = LABEL[original.label] if original else before
        refs = [
            c.ref
            for f in ([original] if original else findings)
            if f.chunk
            for c in (f.inspected or (f.chunk,))
        ]
        raw, p = inspect(
            idx, q, use, refs, self.system.ledger, self.manifests[repo], frames
        )
        coverage = None
        if (
            self.arm == "P5"
            and p["evidence"]["eligible"]
            and not p["errors"]
            and self.last_probe.get("votes")
            and propose(base, self.last_probe["votes"])
        ):
            server = self.reader[0] if self.reader else None
            risk = p["risk"]
            coverage = (
                targeted(server, p["evidence"], q, use, risk, end)
                if risk
                else examine(server, p["evidence"], q, use, end)
            )
        proposal = any(x["status"] == "proposed" for x in frames) and not any(
            x["asserted"] and x["operation"] for x in frames
        )

        def arm(k):
            unchanged = mixed and k in ("P2", "P3") and self.arm in ("P4", "P5")
            y = before if unchanged else base
            probe = {} if unchanged else self.last_probe
            which = {"P2": "H0", "P3": "H2", "P4": "H2", "P5": "H4"}[k]
            d = decide(
                which,
                q,
                use,
                y,
                probe,
                raw if k == "P3" else p,
                coverage if k == "P5" else None,
            )
            d.update(arm=k)
            if (
                k in ("P4", "P5")
                and proposal
                and y not in ("irrelevant", "unverifiable_contribution")
            ):
                d.update(
                    label="hypothetical",
                    change=y != "hypothetical",
                    veto=False,
                    reason="proposal without an asserted current operation",
                )
            return d

        arms = {k: arm(k) for k in ("P2", "P3", "P4", "P5")}
        decision = arms[self.arm]
        self.last_hybrid = dict(
            question=q,
            answer=answer,
            repo=repo,
            primary_seconds=primary_time,
            refs=refs,
            decision=decision,
            arms=arms,
            attribution=frames,
            technical_text=use,
            initial=before,
            selection=meta,
            index=idx.stats,
            unfiltered=raw["checks"]["conflicts"],
            **p,
        )
        if not decision["change"]:
            return original
        if decision["label"] in ("unsupported", "hypothetical"):
            return Finding(
                INVERSE[decision["label"]], answer, None, "", decision["reason"]
            )
        chunks = []
        for ref in p["evidence"]["primary"] + p["evidence"]["extension"]:
            path = ref["path"]
            a = ref["start_line"]
            b = ref["end_line"]
            chunk = Chunk(repo, path, a, b, "", ref["quote"], (), ())
            self.system.ledger.sources.setdefault((repo, path), {}).update(
                enumerate(chunk.text.splitlines(), a)
            )
            if not self.system.ledger.permits(dict(chunk.ref, quote=chunk.text)):
                decision.update(
                    label="unsupported",
                    reason="changed citation failed ledger",
                    change=base != "unsupported",
                )
                return Finding("insufficient", answer, None, "", decision["reason"])
            chunks.append(chunk)
        if not chunks:
            decision.update(
                label=base, change=False, reason="no usable citation for change"
            )
            return original
        source = next(
            (
                w["source"]
                for c in p["checks"]["claims"]
                if c["state"] == "CONTRADICTED"
                for w in c["witnesses"]
            ),
            chunks[0].text.splitlines()[0],
        )
        return Finding(
            INVERSE[decision["label"]],
            answer,
            chunks[0],
            source.strip()[:180],
            decision["reason"],
            tuple(chunks),
        )
