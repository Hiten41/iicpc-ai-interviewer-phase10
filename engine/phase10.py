"""Phase 10. Preserve source gates and separate wrong, incomplete and redundant points."""

import re
import time
from .phase9c import Grader as Prior
from .phase9b import FULL, WRONG, PART, ABSTAIN, INVERSE, Finding, Chunk, certify
from .contracts10 import check_contract

ARMS = (
    "phase9c",
    "consensus",
    "evidence",
    "scope",
    "balanced",
    "anchored",
    "requested",
    "contract",
)
PRESERVED = ("hypothetical", "unverifiable_contribution", "irrelevant")


def inherited(a):
    return a.get("decision", {}).get("label", a.get("public_label", ABSTAIN))


# Term overlap never establishes truth. It can flag an unaccounted-for
# condition that appears both in the question and an unmatched proposal.
_IGNORE = set("""the from with when then than that does have had these are whether why
what how which where who happens return returns returning returned handled into before after
will would should there their this its also what output result given arg input value case
each any one does while such between function method answer""".split())


def concepts(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w.rstrip("s") for w in words if len(w) >= 3 and w not in _IGNORE}


def orphan_terms(a, links):
    asked = concepts(a["question"])
    covered = concepts(a["technical_text"])
    absent = set()
    for item in links:
        keys = concepts(item["outcome"].split(":", 1)[0])
        if item["relation"] == "match":
            covered.update(keys)
        elif item["relation"] in ("missing", "unclear"):
            absent.update(keys)
    return sorted((asked & absent) - covered)


def requested_gaps(a, links):
    """Report a visibly unaddressed case, not a new case proposed by the reader.

    Only requested scenario heads count. Strip illustrative examples. An
    unrequested modifier creates a new case, even if the noun is familiar.
    """

    def head(text):
        return concepts(re.split(r"[:(]", text, maxsplit=1)[0]) - {
            "and",
            "for",
            "out",
            "result",
            "type",
            "from",
            "not",
            "inside",
            "outside",
        }

    asked = concepts(a["question"])
    covered = concepts(a["technical_text"])
    for link in links:
        if link["relation"] == "match":
            covered.update(concepts(link["outcome"]))
    missing = set()
    for link in links:
        if link["relation"] != "missing":
            continue
        terms = head(link["outcome"])
        if terms and terms <= asked and not terms.intersection(covered):
            missing.update(terms)
    return sorted(missing)


def observe(a):
    p = a["points"]
    votes = [a[k].get("label") for k in ("direct", "reconciled", "compare")]
    links = p["alignment"]["links"]
    claims = p["reverse"]["claims"]
    # A rhetorical prompt followed by its explanation is not itself a factual assertion.
    # It still has to be followed by a fully checked account.
    rhetorical = {
        c["fragment"]
        for c in claims[:-1]
        if c["quote"].rstrip().endswith("?")
        and re.match(r"^(can|could|what|if|does|is|when)\b", c["quote"], re.I)
    }
    checked = [c for c in claims if c["fragment"] not in rhetorical]
    true = {c["fragment"] for c in checked if c["result"] == "true"}
    matched = [x for x in links if x["relation"] == "match" and x["fragment"] in true]
    covered = {x["fragment"] for x in matched}
    ready = bool(
        links
        and checked
        and a["allow"]
        and not a["effect"]
        and not a["conflict"]
        and all(
            p[k]["status"] == "ok"
            for k in ("alignment", "reverse", "claims", "desired", "scope")
        )
    )
    return dict(
        votes=votes,
        ready=ready,
        compared=votes[-1],
        orphans=orphan_terms(a, links),
        gaps=requested_gaps(a, links),
        matched=len(matched),
        linked=len(covered),
        required=len(links),
        all_matched=bool(links and len(links) == len(matched)),
        all_supported=bool(checked and len(checked) == len(true)),
        refuted=any(x["relation"] == "opposite" for x in links),
        rejected=any(c["result"] == "false" for c in checked),
        accurate=p["claims"]["status"] == "ok" and p["claims"]["text"] == "accurate",
        scope=p["scope"].get("text", ""),
        rhetorical=sorted(rhetorical),
    )


def decide(a, s, mode):
    base = inherited(a)
    if base in PRESERVED or a["conflict"] or a["effect"]:
        return base, "inherited safeguard"
    if not s["ready"]:
        return base if base != FULL else ABSTAIN, "missing trustworthy checks"
    v = s["votes"]
    unanimous = v.count(FULL) == 3
    clean = s["accurate"] and s["all_supported"] and not s["refuted"]
    complete = s["scope"] == "complete"
    distributed = s["linked"] >= 2
    if mode == "consensus":
        if unanimous and clean:
            return FULL, "source consensus with validated claims"
        return base, "prior decision"
    if s["rejected"] and WRONG in v:
        return WRONG, "disputed candidate claim corroborated by a grader"
    if s["refuted"] and v.count(WRONG) >= 2:
        return WRONG, "opposite outcome and corroborating votes"
    # A source vote for a false assertion must not become a partial solely
    # because the model proposed an additional, unmatched obligation.
    if (
        base == PART
        and v.count(WRONG) >= 2
        and s["compared"] == WRONG
        and complete
        and (mode not in ("anchored", "requested") or v[1] != FULL)
    ):
        return WRONG, "two disagreements on a complete response"
    if base == FULL and not clean:
        return ABSTAIN, "insufficient independent support"
    if clean and s["all_matched"]:
        if complete or distributed:
            if base == FULL or (v.count(FULL) >= 2 and s["compared"] == FULL):
                return FULL, "verified requested outcomes with corroboration"
        elif s["scope"] == "incomplete":
            if unanimous:
                return PART, "multiple requested cases attributed to one passage"
            if base == FULL:
                return ABSTAIN, "coverage unresolved and source votes disagree"
    if not s["all_matched"] and clean and s["matched"] >= 2:
        # Redundant facts proposed by the same reader are correlated. Distinct
        # matching answer passages and whole-answer votes carry independent roles.
        if mode in ("anchored", "requested"):
            missing = s["orphans"] if mode == "anchored" else s["gaps"]
            # Count distinct statements after the reverse pass. Several expected
            # outcomes can arise from the same concise response, but a sole
            # statement is not enough to bypass a recorded omission.
            span_ok = (
                distributed
                or (
                    len(a["points"]["reverse"]["claims"]) >= 2
                    and (complete or unanimous)
                )
            ) and not missing
        elif mode == "evidence":
            span_ok = distributed
        elif mode == "scope":
            span_ok = complete
        else:
            span_ok = distributed or (
                complete
                and s["matched"] >= 3
                and s["linked"]
                and len(a["points"]["reverse"]["claims"]) >= 2
            )
        if span_ok and (
            unanimous or (v.count(FULL) >= 2 and WRONG not in v and complete)
        ):
            return FULL, "corroborated behavior despite redundant proposed obligations"
    if (
        clean
        and s["scope"] == "incomplete"
        and s["matched"] < s["required"]
        and FULL in v
    ):
        return PART, "true but incomplete coverage"
    if base == FULL:
        return ABSTAIN, "independent coverage not established"
    return base, "prior decision"


def replay(a):
    """Re-evaluate a frozen 9C observation. No answer labels or benchmark fields."""
    if "grade10" in a:
        a = dict(a, decision=a["grade10"]["prior"])
    base = inherited(a)
    s = observe(a) if "points" in a else {}
    policies = {k: base for k in ARMS}
    reason = "inherited fallback"
    if s:
        for k in (
            "consensus",
            "evidence",
            "scope",
            "balanced",
            "anchored",
            "requested",
        ):
            policies[k], reason = decide(a, s, k)
    contract = check_contract(a) if base not in PRESERVED else None
    final = policies["requested"]
    if (
        contract
        and not a.get("conflict")
        and not a.get("effect")
        and not a.get("risks")
        and not a.get("errors")
        and (not s or a.get("allow"))
    ):
        final, reason = contract["label"], "closed source contract"
    if a.get("public_check") and a["public_check"] != "retained":
        final, reason = a["public_label"], "inherited public check"
    policies["contract"] = final
    return dict(
        label=final,
        reason=reason,
        prior=a.get("decision"),
        signals=s,
        contract=contract,
        policies=policies,
    )


class Grader(Prior):
    def review(self, card, answer, findings):
        t = time.monotonic()
        prev = super().review(card, answer, findings)
        a = self.last_hybrid
        if (
            not a
            or "selection" not in a
            or card.get("area") == "ownership"
            or len(answer) > 700
        ):
            return prev
        if time.monotonic() >= getattr(self, "record_deadline", t + 18):
            return prev
        decision = replay(a)
        a["grade10"] = decision
        grade = decision["label"]
        old = inherited(a)
        reason = decision["reason"]
        a.update(
            decision=dict(label=grade, base=old, arm="phase10", reason=reason),
            assessment_seconds=time.monotonic() - t,
        )
        if grade == old:
            return prev
        if grade == ABSTAIN or grade in PRESERVED:
            return Finding(INVERSE[grade], answer, raw=reason)
        ledger = self.system.ledger
        repo = a["repo"]
        refs = [v["ref"] for v in a["selection"]["ranges"]]
        if (
            not refs
            or repo not in self.paths
            or not all(certify(repo, self.paths[repo].files, r, ledger) for r in refs)
        ):
            return Finding("insufficient", answer, raw="unverified source")
        chunks = []
        for r in refs:
            c = Chunk(
                repo, r["path"], r["start_line"], r["end_line"], "", r["quote"], (), ()
            )
            ledger.sources.setdefault((repo, c.path), {}).update(
                enumerate(c.text.splitlines(), c.start)
            )
            if not ledger.permits(dict(c.ref, quote=c.text)):
                return Finding("insufficient", answer, raw="citation rejected")
            chunks.append(c)
        witness = next(
            (s.strip() for s in chunks[0].text.splitlines() if s.strip()), ""
        )
        return Finding(
            INVERSE[grade], answer, chunks[0], witness[:180], reason, tuple(chunks)
        )
