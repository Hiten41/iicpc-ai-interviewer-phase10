"""Official seven-method class. Its state belongs to one interview at a time."""

import copy
import time
from engine import resident, system10
import os
import re
from collections import Counter

from engine.evidence import Index, clean, diff_observation, inventory, safe_read, short
from engine.generative import classify
from engine.assessment import (
    phase,
    verify_scope,
    QUOTED,
    SELF,
    bounded_atoms,
    claim_trace,
    judge_claim,
    relevant,
    scoped_refs,
    summarize,
)
from engine.judge import (
    ACTION,
    CONTRIB,
    DENY,
    REASON,
    TRIAL_SOURCE,
    atoms,
    concepts,
)
from engine.bank import choose, decision_cards, import_edges
from engine.models import active
from engine.prepare import extract_projects, prepare, requirements
from engine.provenance import Ledger, normalize
from engine.questions import boundary
from engine.retrieval import QuestionIndex

AREAS = ("understanding", "ownership", "design_reasoning", "job_fit")


def unique(items):
    seen = set()
    result = []
    for obj in items:
        key = tuple(sorted(obj.items()))
        if key not in seen:
            result.append(obj)
            seen.add(key)
    return result


def trace(name, raw, threshold, verdict):
    return dict(
        name=name, raw_value=raw, threshold=threshold, verdict=verdict, source=TRIAL_SOURCE
    )


def scope(question):
    if re.search(
        r"\b(?:your (?:part|change|contribution)|personally|you (?:build|write|change)|commit|contribut|authorship)",
        question,
        re.I,
    ):
        return "ownership"
    if re.search(
        r"\b(?:why|trade.?off|alternative|instead|would|adapt|constraint)", question, re.I
    ):
        return "design_reasoning"
    return "understanding"


class InterviewSystem:
    def __init__(self, planner="coverage", atomic=True):
        self.v10 = (
            os.getenv("INTERVIEW_SYSTEM_PHASE") == "10"
            or os.getenv("INTERVIEW_GRADER") == "phase10"
        )
        self.planner = planner
        self.atomic = atomic
        self.projects = []
        self.turns = []
        self.pending = None
        self.last = None
        self.req = []
        self.cards = []
        self.mode = "copilot"
        self.history = {}
        self.resident = None
        self.model = None
        self.index = Index([])
        self.signals = []
        self.facts = {}
        self.by_key = {}

    def start(self, resume, repos, job_description, build_results, mode):
        self.__init__(self.planner, self.atomic)
        self.mode = mode
        self.resident = resident.load()
        self.model = active("nli")
        self.req = requirements(safe_read(job_description.get("path")))
        listed = extract_projects(safe_read(resume.get("text_path")), repos)
        chunks = []
        builds = {b["repo"]: b for b in build_results}
        self.inventory = {}
        for r in repos:
            source, self.history[r["name"]], self.inventory[r["name"]] = inventory(r)
            chunks.extend(source)
        self.ledger = Ledger(
            chunks,
            self.history,
            safe_read(resume.get("text_path")),
            safe_read(job_description.get("path")),
            {
                name: [safe_read(b.get("build_log_path")), safe_read(b.get("run_output_path"))]
                for name, b in builds.items()
            },
        )
        self.question_index = QuestionIndex(chunks)
        self.edges = import_edges(chunks)
        from engine.bindings import callees

        callees(chunks, self.edges)
        self.index = Index(chunks)
        self.by_key = {c.key: c for c in chunks}
        ranked = []
        for p in listed:
            info, score, anchor, matches = prepare(
                p,
                self.index,
                self.req,
                builds.get(p["repo"], {}),
                self.history.get(p["repo"], {}),
                self.model,
            )
            for field in ("claims", "statements"):
                for item in info[field]:
                    item["evidence"] = [e for e in item["evidence"] if self.ledger.permits(e)]
            ranked.append((info, score, anchor, matches))
        ranked.sort(key=lambda r: (-r[1], r[0]["name"].casefold()))
        for info, score, anchor, matches in ranked:
            self.projects.append(info)
            if anchor and anchor.path in self.history.get(anchor.repo, {}):
                commit = self.history[anchor.repo][anchor.path]
                path = next(r["path"] for r in repos if r["name"] == anchor.repo)
                change = diff_observation(path, anchor.path, commit)
                if change:
                    self.facts[anchor.key] = change
                    info["statements"].append(
                        dict(
                            text=f"The patch {change['direction']} this line in {anchor.path}: {change['line']}",
                            evidence=[dict(type="commit", repo=anchor.repo, commit=commit)],
                        )
                    )
            self.signals.append(
                trace(
                    "Repository limits for " + info["name"],
                    str(self.inventory.get(info["repo"], {})),
                    "192 files, 3 MB of blobs, 3000 sections per repository",
                    "bounded static scan",
                )
            )
            self.signals.append(
                trace(
                    "Project requirement retrieval " + info["name"],
                    round(score, 5),
                    "descending mean of best implementation or requirement matches for must-haves",
                    "preparation order only",
                )
            )
            for claim in info["claims"]:
                for ch in claim["checks"]:
                    self.signals.append(
                        trace(
                            "Résumé check in " + info["name"],
                            ch["signal"] or "no matching operation",
                            "exact structural or supplied-run witness for a scoped part, unresolved remainder retained",
                            ch["status"],
                        )
                    )
            if self.inventory.get(info["repo"], {}).get("incomplete"):
                info[
                    "overview"
                ] += " The source scan was partial. Unexamined files and older history may contain additional evidence."
            self.cards.extend(self._cards(info, anchor, matches))
        if self.v10:
            system10.enrich(self, repos)
        plan = []
        for area in AREAS:
            candidate = next((x for x in self.cards if x["area"] == area), None)
            plan.append(
                dict(
                    area=area,
                    focus=(
                        candidate["question"]
                        if candidate
                        else "Collect evidence for "
                        + area.replace("_", " ")
                        + " if a project anchor becomes available."
                    ),
                )
            )
        summary = (
            " ".join(p["name"] + " — " + p["overview"] for p in self.projects)
            or "No résumé project could be identified."
        )
        if (
            os.getenv("INTERVIEW_GRADER") == "phase10"
            and os.getenv("INTERVIEW_STUDY_MODE", "trace") != "off"
        ):
            from engine.phase10 import Grader
        elif (
            os.getenv("INTERVIEW_GRADER") == "phase9c"
            and os.getenv("INTERVIEW_STUDY_MODE", "trace") != "off"
        ):
            from engine.phase9c import Grader
        elif (
            os.getenv("INTERVIEW_GRADER") == "phase9b"
            and os.getenv("INTERVIEW_STUDY_MODE", "trace") != "off"
        ):
            from engine.phase9b import Grader
        elif (
            os.getenv("INTERVIEW_GRADER") == "phase9"
            and os.getenv("INTERVIEW_STUDY_MODE", "trace") != "off"
        ):
            from engine.phase9 import Grader
        elif (
            os.getenv("INTERVIEW_GRADER") == "phase8"
            and os.getenv("INTERVIEW_STUDY_MODE", "trace") != "off"
        ):
            from engine.hybrid8 import Grader
        elif (
            os.getenv("INTERVIEW_GRADER") == "phase7"
            and os.getenv("INTERVIEW_STUDY_MODE", "trace") != "off"
        ):
            from engine.phase7 import Grader
        elif (
            os.getenv("INTERVIEW_GRADER") == "phase6"
            and os.getenv("INTERVIEW_STUDY_MODE", "trace") != "off"
        ):
            from engine.verification import Grader
        elif (
            os.getenv("INTERVIEW_LIVE_POLICY")
            and os.getenv("INTERVIEW_STUDY_MODE", "trace") != "off"
        ):
            from engine.outcome import Grader
        else:
            from engine.augmentation import Grader
        self.study = Grader(self, repos)
        return copy.deepcopy(dict(summary=summary, projects=self.projects, plan=plan))

    def _cards(self, info, anchor, matches):
        repo, name = info["repo"], info["name"]
        if not anchor:
            return [
                dict(
                    area="ownership",
                    project=name,
                    repo=repo,
                    question=f"Which contribution to {name} could we verify from a source file or test?",
                    reason="A source anchor is missing.",
                    evidence=[],
                    chunk=None,
                    req=None,
                    kind="missing",
                )
            ]
        hist = self.history.get(repo, {})
        pool = [
            c
            for c in self.index.chunks
            if c.repo == repo and c.symbol and "test" not in c.path.lower()
        ]
        alternative = next((c for c in pool if c.path != anchor.path and concepts(c)), anchor)

        def card(area, c, q, why, kind, req=None, extra=()):
            return dict(
                area=area,
                project=name,
                repo=repo,
                question=q,
                reason=why,
                evidence=[c.ref, *extra],
                chunk=c,
                req=req,
                kind=kind,
            )

        label = f"{anchor.label} in {anchor.path}"
        yield_cards = [
            card(
                "understanding",
                anchor,
                f"In {name}, what does {label} do with its input, and what result can a caller observe?",
                "Establish the data flow at a specific implementation point.",
                "flow",
            )
        ]
        commit = hist.get(anchor.path)
        location = (
            f"change to {anchor.path} in commit {commit[:9]}"
            if commit
            else f"implementation of {label}"
        )
        patch = self.facts.get(anchor.key)
        history_question = (
            f"Commit {commit[:9]} {patch['direction']} “{patch['line']}” in {anchor.path}. Which part, if any, did you contribute, and how could we verify it?"
            if patch
            else f"What part of the {location} was yours, and how did you check that it worked?"
        )
        refs = [dict(type="commit", repo=repo, commit=commit)] if commit else []
        yield_cards.append(
            card(
                "ownership",
                anchor,
                history_question,
                "Separate personal contribution from familiarity with the current source.",
                "history",
                extra=refs,
            )
        )
        yield_cards.append(
            card(
                "design_reasoning",
                alternative,
                f"Which alternative to the approach in {alternative.label} at {alternative.path} did you consider, and what cost drove the choice?",
                "Look for a specific design constraint and its consequence.",
                "tradeoff",
            )
        )
        yield_cards.append(
            card(
                "design_reasoning",
                anchor,
                f"If input volume rose tenfold, what would you change first in {label}, and how would you test the change?",
                "Probe whether the candidate can adapt the current mechanism.",
                "extension",
            )
        )
        yield_cards.append(
            card(
                "ownership",
                alternative,
                f"Trace a change you personally made in {alternative.path} from the original failure to the regression check.",
                "Seek an independent account of a concrete change.",
                "contribution",
            )
        )
        scenario = next(
            ((c, boundary(c)) for c in [anchor, alternative, *pool] if boundary(c)), None
        )
        if info["build_status"] == "failure":
            diagnostic = next(
                (
                    e
                    for item in info["statements"]
                    for e in item["evidence"]
                    if e["type"] == "build" and e.get("quote")
                ),
                None,
            )
            if diagnostic:
                yield_cards.insert(
                    1,
                    card(
                        "understanding",
                        anchor,
                        f"The supplied build for {name} reports “{short(diagnostic['quote'], 90)}”. What would you inspect first to reproduce and isolate the failure?",
                        "Check diagnostic reasoning without treating build failure as an authorship signal.",
                        "build",
                        extra=[diagnostic],
                    ),
                )
        if scenario:
            c, q = scenario
            yield_cards.insert(
                2,
                card(
                    "design_reasoning",
                    c,
                    q,
                    "Test a consequence of an operation visible in this path.",
                    "failure",
                ),
            )
        adjacent = self.edges.get(anchor.key)
        if adjacent:
            yield_cards.append(
                card(
                    "understanding",
                    anchor,
                    f"Trace a value from {anchor.label} in {anchor.path} to {adjacent.symbol} in {adjacent.path}. What changes before the caller receives it?",
                    "Check the apparent cross-file call against both implementations.",
                    "cross_file",
                    extra=[adjacent.ref],
                )
            )
        unresolved = next(
            (
                claim
                for claim in info["claims"]
                if claim["status"] == "unverifiable"
                and any(e["type"] == "code" for e in claim["evidence"])
            ),
            None,
        )
        if unresolved:
            ref = next(e for e in unresolved["evidence"] if e["type"] == "code")
            c = self.by_key[(ref["repo"], ref["path"], ref["start_line"], ref["end_line"])]
            part = short(unresolved["claim"], 100).rstrip(".")
            yield_cards.append(
                card(
                    "ownership",
                    c,
                    f"Your résumé says “{part}”. Which change or test in {c.path} would let us check your contribution?",
                    "Resolve an unverified résumé claim using a concrete artifact.",
                    "claim",
                    extra=[unresolved["evidence"][0]],
                )
            )
        matched = {r for _, r, _, _ in matches}
        matches = list(matches) + [(0, r, anchor, p) for r, p in self.req if r not in matched]
        for _, req, c, _ in matches:
            topic = short(req.split(":")[0], 72).rstrip(".")
            yield_cards.append(
                card(
                    "job_fit",
                    c,
                    f"For the job requirement “{topic}”, how would you demonstrate that {c.label} in {c.path} meets it or identify a gap?",
                    "Connect a concrete job requirement with inspectable implementation evidence.",
                    "job",
                    req,
                    [{"type": "job_description", "quote": req}],
                )
            )
        return decision_cards(name, pool, self.edges) + yield_cards

    def _select(self):
        if len(self.turns) >= 10:
            return None
        if self.v10 and self.planner == "coverage":
            return system10.choose(self)
        if self.planner in {"coverage", "uncertainty_v2", "contradiction"}:
            return choose(self.cards, self.turns, self.planner, self.mode)
        used = {t["q"] for t in self.turns}
        remaining = [c for c in self.cards if c["question"] not in used]
        if not remaining:
            return None
        last = self.turns[-1] if self.turns else None
        if (
            self.mode == "ai_only"
            and len(self.turns) >= 4
            and all(
                t["status"] == "insufficient" and not t["has_content"] for t in self.turns[-4:]
            )
        ):
            return None
        if (
            self.planner != "static"
            and last
            and last["status"] in ("contradicted", "insufficient", "partial")
            and last["chunk"]
            and last["kind"] != "probe"
        ):
            c = last["chunk"]
            phrase = (
                "Which input would exercise that behavior"
                if last["status"] == "contradicted"
                else "What concrete input and observed output would demonstrate your explanation"
            )
            q = f"{phrase} at {c.label} in {c.path}?"
            if q not in used:
                return dict(
                    area=last["area"],
                    project=last["project"],
                    repo=c.repo,
                    question=q,
                    reason="The preceding answer left a specific behavior unresolved.",
                    evidence=unique([c.ref] + last["ev"]),
                    chunk=c,
                    req=last["req"],
                    kind="probe",
                )
        if self.planner == "static":
            return remaining[0]
        areas = Counter(t["area"] for t in self.turns)
        projects = Counter(t["project"] for t in self.turns)
        assessed = {(t["area"], t["req"]) for t in self.turns if t["level"] is not None}
        if (
            self.mode == "ai_only"
            and last
            and (
                all((a, None) in assessed for a in AREAS[:3])
                and all(("job_fit", r) in assessed for r, _ in self.req)
                and all(projects[p["name"]] for p in self.projects)
            )
        ):
            return None

        def priority(c):
            unresolved = (
                (c["area"], c["req"]) not in assessed if self.planner == "uncertainty" else False
            )
            return (
                areas[c["area"]] > 0,
                projects[c["project"]] > 0,
                not unresolved,
                areas[c["area"]],
                projects[c["project"]],
            )

        return min(remaining, key=priority)

    def suggest(self):
        c = self.pending or self._select()
        if not c:
            return dict(
                question=None,
                reason="The available evidence, remaining topics and interview budget warrant ending this interview.",
            )
        return copy.deepcopy(
            {k: c[k] for k in ("question", "reason", "area", "project", "evidence")
             if k != "project" or c[k].strip()}
        )

    def asked(self, question):
        if len(self.turns) >= 10:
            return {}
        proposed = self._select()
        if proposed and question == proposed["question"]:
            self.pending = proposed
            return {}
        mentions = [
            p
            for p in self.projects
            if p["repo"]
            and (p["repo"].lower() in question.lower() or p["name"].lower() in question.lower())
        ]
        found = (
            self.question_index.find(
                question, 2, mentions[0]["repo"] if len(mentions) == 1 else None
            )
            if clean(question)
            else []
        )
        anchor = found[0][0] if found else None
        p = next((p for p in self.projects if anchor and p["repo"] == anchor.repo), None)
        req = next((r for r, _ in self.req if r.lower() in question.lower()), None)
        if self.v10:
            req = system10.match_requirement(self.req, question) if clean(question) else None
            if not anchor and len(mentions) == 1:
                p = mentions[0]
            elif not anchor and len(self.history) == 1:
                p = next((p for p in self.projects if p["repo"] in self.history), None)
        area = scope(question)
        linked_topic = None
        if self.v10 and area == "understanding" and not req:
            linked_topic = system10.exact_topic(self.req, question, anchor)
        if req and not (self.v10 and area == "ownership"):
            area = "job_fit"
        elif self.v10 and area == "ownership":
            req = None
        self.pending = dict(
            area=area,
            project=p["name"] if p else "",
            repo=anchor.repo if anchor else (p["repo"] if p and self.v10 else None),
            question=question,
            reason="The interviewer supplied this question.",
            evidence=[anchor.ref] if anchor else [],
            chunk=anchor,
            req=req or linked_topic,
            linked_topic=linked_topic,
            kind="override",
        )
        return {}

    def record(self, candidate_answer):
        if self.pending is None:
            return copy.deepcopy(
                self.last
                or dict(
                    assessment="No question is awaiting an answer.", follow_up=None, evidence=[]
                )
            )
        started = time.perf_counter()
        card = self.pending
        self.pending = None
        number = len(self.turns) + 1
        anchor = card["chunk"]
        text = candidate_answer[:4800]
        refs = (
            [c for c, _ in self.question_index.find(card["question"], 4, card["repo"])]
            if anchor
            else []
        )
        if anchor:
            refs = [anchor] + [c for c in refs if c.key != anchor.key]
        findings = [
            judge_claim(
                card["question"],
                atom,
                scoped_refs(self.question_index, card["question"], atom, card["repo"], refs),
                self.model,
                anchor,
            )
            for atom in bounded_atoms(candidate_answer, self.atomic)
        ]
        judgment = resident.review(self, card, findings, refs, started)
        if not self.resident:
            self._review_uncertain(card, findings, refs)
        if phase() == "F" and hasattr(self, "study"):
            if hasattr(self.study, "last_hybrid"):
                self.study.record_deadline = time.monotonic() + max(
                    0, 18.6 - (time.perf_counter() - started)
                )
                self.study.last_hybrid = None
            assessed = (
                self.study.review(card, text, findings) if len(candidate_answer) <= 2800 else None
            )
            if assessed is not None:
                findings = [assessed]
        if phase() == "F":
            if self.v10 and card["area"] != "ownership" and len(text) <= 700:
                conflict = system10.opposite_arithmetic(
                    getattr(self.study, "last_hybrid", None), card["question"], text
                )
                if conflict and self.ledger.permits(
                    dict(conflict.chunk.ref, quote=conflict.chunk.text)
                ):
                    findings = [conflict]
            verify_scope(findings, card["question"], self.ledger)
        unresolved = self.v10 and not card.get("repo") and len(self.history) != 1
        if unresolved:
            from engine.judge import Finding

            findings = [Finding("insufficient", text, raw="unresolved repository")]
        status = summarize(findings)
        selected = next(
            (f for f in findings if f.label == status),
            next((f for f in findings if f.chunk), None),
        )
        evidence = [
            c.ref
            for f in findings
            if f.chunk and f.label in {"supported", "partial", "contradicted"}
            for c in (f.inspected or (f.chunk,))
        ]
        detail = ""
        observed = (
            system10.observation(
                selected,
                card["question"],
                text,
                self.ledger,
                getattr(self.study, "last_hybrid", None),
            )
            if self.v10
            else None
        )
        if selected and selected.chunk:
            evidence = unique(evidence + [selected.chunk.ref])
            if short(selected.atom) and short(selected.atom) in short(text, len(text)):
                evidence.append(dict(type="answer", turn=number, quote=short(selected.atom)))
            detail = (
                f" The source observation at {selected.chunk.path}:{selected.chunk.start} is “{selected.witness}”."
                if selected.witness
                else ""
            )
        elif anchor:
            evidence = [anchor.ref]
        if self.v10:
            detail = ""
            if observed:
                evidence = unique([observed, *evidence])
                detail = f" In {observed['path']} at line {observed['start_line']}, the code reads “{observed['quote']}”."
        if selected and selected.chunk and selected.witness and not self.v10:
            prior = next(
                (
                    i
                    for i, t in enumerate(self.turns, 1)
                    if t.get("witness") == selected.witness
                    and t.get("chunk")
                    and t["chunk"].repo == selected.chunk.repo
                    and {t["status"], status} == {"supported", "contradicted"}
                ),
                None,
            )
            if prior:
                detail += f" This differs from the account in turn {prior}."
                evidence = unique(evidence + self.turns[prior - 1]["ev"])
        if card["kind"] in {"build", "job", "claim"} and evidence:
            evidence = unique(evidence + card["evidence"][1:])
        if card["kind"] == "history" and evidence:
            evidence = unique(evidence + [e for e in card["evidence"] if e["type"] == "commit"])
        if not any(e["type"] == "answer" and e["turn"] == number for e in evidence):
            quote = next((short(atom) for atom in atoms(text)), None)
            if quote:
                evidence.append(dict(type="answer", turn=number, quote=quote))
        patch = system10.patch_claim(self, card, text, status) if self.v10 else None
        if patch:
            evidence = unique(
                [
                    anchor.ref,
                    dict(type="commit", repo=anchor.repo, commit=patch["commit"]),
                    dict(type="answer", turn=number, quote=patch["quote"]),
                    dict(type="answer", turn=number, quote=patch["check"]),
                    *evidence,
                ]
            )
        if self.v10 and card["req"] and evidence:
            evidence = unique([*evidence, dict(type="job_description", quote=card["req"])])
        self.ledger.answers.append(normalize(candidate_answer))
        evidence = [e for e in evidence if self.ledger.permits(e)]
        if not (
            any(e["type"] == "answer" and e["turn"] == number for e in evidence)
            and any(e["type"] == "code" for e in evidence)
        ):
            status = "insufficient"
            detail = ""
        if hasattr(self, "study") and getattr(self.study, "last_hybrid", None):
            from engine.assessment import LABEL as public_labels

            trace = self.study.last_hybrid
            trace.update(
                public_label=public_labels[status],
                public_evidence=evidence,
                public_check=(
                    "retained"
                    if (trace.get("decision") or {}).get("label") == public_labels[status]
                    else "changed by inherited scope or citation check"
                ),
            )
        level = None
        # A rationale earns skill credit only after the underlying technical proposition is verified.
        if status == "supported":
            level = (
                2
                if any(
                    f.label == "supported"
                    and f.raw != "named literal"
                    and ACTION.search(f.witness)
                    for f in findings
                )
                else 1
            )
        elif status == "partial":
            level = 1
        if (
            status in ("supported", "partial")
            and card["area"] == "design_reasoning"
            and any(REASON.search(f.atom) and f.label == "supported" for f in findings)
        ):
            level = 3
        if (
            status == "proposal"
            and card["area"] == "design_reasoning"
            and selected
            and selected.raw != "explicit proposal; technical effect unverified"
            and REASON.search(selected.atom)
            and re.search(r"\b(?:test|assert|measure|compare|simulate|expect)\w*", text, re.I)
        ):
            level = 4
        label = {
            "personal": "The answer describes personal involvement. Identity and authorship remain unverified.",
            "irrelevant": "The cited fact concerns a different issue from the question.",
            "supported": "The answer contains a supported technical detail.",
            "contradicted": "A specific assertion conflicts with the cited implementation.",
            "partial": "Part of the answer matches an implementation detail; the remaining explanation needs checking.",
            "proposal": "The answer offers a source-related design alternative.",
            "insufficient": "The answer gives insufficient evidence for this question.",
        }[status]
        if (
            status == "proposal"
            and selected
            and selected.raw == "explicit proposal; technical effect unverified"
        ):
            label = "The answer proposes a design change. Its effect is unverified."
        if card["area"] == "ownership" and not (
            CONTRIB.search(text) and status in ("supported", "partial")
        ):
            level = None
        deny = (
            card["area"] == "ownership"
            and anchor is not None
            and not QUOTED.search(text)
            and not SELF.search(text)
            and any(
                DENY.search(f.atom)
                and not re.search(r"\b(?:if|suppose|example|quote|said)\b", f.atom, re.I)
                for f in findings
            )
        )
        contribution = (
            card["area"] == "ownership"
            and any(CONTRIB.search(f.atom) for f in findings)
            and status == "supported"
            and anchor is not None
            and selected is not None
            and selected.chunk is not None
            and selected.chunk.path == anchor.path
        )
        disputed = False
        if self.v10:
            deny = (
                card["area"] == "ownership"
                and anchor is not None
                and system10.disclaims_project(candidate_answer)
            )
            if unresolved:
                label = "I could not identify the project for this question. The answer remains unassessed."
            elif patch:
                label = "The stated edit matches the cited patch. The test account and identity remain unverified."
                contribution = True
            elif deny:
                label = "The candidate explicitly denies contributing to this project."
            if (
                status == "contradicted"
                and selected
                and selected.raw == "single returned integer offset disagrees at zero"
            ):
                label += " Substituting zero gives different offsets."
            level = system10.level_for(card, text, status, level, observed, patch)
            if (
                level
                and card.get("linked_topic")
                and (not selected or not selected.chunk or selected.chunk.path != anchor.path)
            ):
                card = dict(card, req=None)
            if observed and status in ("supported", "contradicted"):
                for i, previous in enumerate(self.turns, 1):
                    if (
                        previous.get("line") == observed
                        and normalize(previous["q"]).casefold()
                        == normalize(card["question"]).casefold()
                        and {status, previous["status"]} == {"contradicted", "supported"}
                    ):
                        previous["disputed"] = disputed = True
                        detail += f" The accounts for this question differ from turn {i}."
                        evidence = unique(evidence + previous["ev"])
            if not card["project"] and selected and selected.chunk:
                card = dict(
                    card,
                    project=next(
                        (p["name"] for p in self.projects if p["repo"] == selected.chunk.repo), ""
                    ),
                )
        self.turns.append(
            dict(
                q=card["question"],
                patch=patch,
                line=observed,
                disputed=disputed,
                unresolved=unresolved,
                answer_terms=bool(clean(text) and len(system10.tags(text)) >= 2),
                audit=(
                    system10.turn_audit(getattr(self.study, "last_hybrid", None), findings)
                    if self.v10
                    else ""
                ),
                area=card["area"],
                req=card["req"],
                project=card["project"],
                kind=card["kind"],
                chunk=anchor,
                level=level,
                ev=evidence,
                status=status,
                detail=label + detail,
                witness=selected.witness if selected else "",
                source_path=selected.chunk.path if selected and selected.chunk else None,
                denial=deny,
                contribution=contribution,
                has_content=bool(
                    selected
                    and selected.chunk
                    and status not in {"insufficient", "irrelevant", "personal"}
                )
                or bool(deny or patch),
                model_judgment=judgment,
                checks=[(f.label, f.raw) for f in findings],
                claims=[claim_trace(f, card["question"], anchor) for f in findings],
                personal_claim=bool(
                    (SELF.search(text) and not QUOTED.search(text))
                    or (
                        self.v10
                        and re.search(
                            r"\bI (?:worked|made|contributed|fixed|helped|modified|changed|removed|maintained|designed|owned|tested)\b",
                            text,
                            re.I,
                        )
                    )
                ),
            )
        )
        nxt = self._select()
        self.last = dict(
            assessment=label + detail,
            follow_up=nxt["question"] if nxt else None,
            evidence=evidence,
        )
        return copy.deepcopy(self.last)

    def _review_uncertain(self, card, findings, refs):
        weights = os.environ.get("INTERVIEW_GGUF")
        exe = os.environ.get("INTERVIEW_LLAMA")
        if not (weights and exe and self.model and refs):
            return
        candidates = [
            f
            for f in findings
            if f.label == "insufficient"
            and not f.raw.startswith(
                (
                    "operation lacks",
                    "unresolved returned",
                    "unverified qualifier",
                    "additional operation",
                )
            )
            and ACTION.search(f.atom)
            and clean(f.atom)
        ]
        if not candidates:
            return
        pairs = [(fact, c) for c in refs for fact in concepts(c)][:5]
        if not pairs:
            return
        f = candidates[0]
        try:
            prediction = classify(
                exe, weights, card["question"], f.atom, [x[0] for x in pairs], timeout=7
            )
        except (OSError, ValueError):
            prediction = {"label": "insufficient", "source": 0, "valid_output": False}
        self.signals.append(
            trace(
                "Local model evidence nomination",
                str((prediction["label"], prediction["source"], prediction["valid_output"])),
                "valid ID 1..N and independent NLI entailment >= 0.88",
                "checked against the local source inventory",
            )
        )
        if phase() == "F":
            # The optional legacy binary may nominate a fact but cannot bypass Phase 4 verification.
            return
        i = prediction["source"]
        if (
            prediction["valid_output"]
            and prediction["label"] == "supported"
            and 1 <= i <= len(pairs)
        ):
            fact, c = pairs[i - 1]
            score = self.model.infer([(fact, f.atom)])[0]["entailment"]
            candidate = type(f)("supported", f.atom, c, fact, "local nomination")
            if score >= 0.88 and relevant(card["question"], f.atom, candidate, card["chunk"]):
                f.label = "supported"
                f.chunk = c
                f.witness = fact
                f.raw = f"local evidence nomination; NLI entailment={score:.4f}"

    def notes(self):
        notes = dict(verified=[], contradicted=[], unclear=[])
        for i, t in enumerate(self.turns, 1):
            bucket = {"supported": "verified", "contradicted": "contradicted"}.get(
                t["status"], "unclear"
            )
            notes[bucket].append(
                dict(text=f"Turn {i}, {t['area']}: {t['detail']}", evidence=t["ev"])
            )
        return copy.deepcopy(notes)

    def report(self):
        projects = []
        heuristics = list(self.signals)
        heuristics.append(
            trace(
                "AI-only stopping",
                str([t["has_content"] for t in self.turns]),
                "4 consecutive answers without a technical anchor or explicit disclosure, or full coverage, or 10 questions",
                "check end condition at each selection",
            )
        )
        heuristics.append(
            trace(
                "Skill rubric",
                str([t["level"] for t in self.turns]),
                "1 observed fact, 2 operation, 3 verified rationale, 4 grounded design alternative with consequence and test",
                "maximum demonstrated level per area",
            )
        )
        for p in self.projects:
            turns = [t for t in self.turns if t["project"] == p["name"]]
            claims = [t for t in turns if t["contribution"]]
            independent = {t["source_path"] for t in claims if t["source_path"]}
            denials = [t for t in turns if t["denial"]]
            if self.v10:
                verdict, basis = system10.authorship(turns)
            elif (
                len({normalize(t["q"]).casefold().rstrip(" .?!") for t in denials}) >= 2
                and not any(t["personal_claim"] or t["contribution"] for t in turns)
                and all(
                    any(e["type"] == "answer" for e in t["ev"])
                    and any(e["type"] == "code" for e in t["ev"])
                    for t in denials
                )
            ):
                verdict = "Not Author"
                basis = denials
            # The kit supplies repository history but no authenticated candidate-to-commit binding.
            else:
                verdict = "Inconclusive"
                basis = turns
            heuristics.append(
                trace(
                    "Ownership evidence for " + p["name"],
                    f"{len(independent)} contribution paths, {len(denials)} explicit denials, {sum(bool(t.get('patch')) for t in turns)} matched edit accounts",
                    (
                        "Two different edits, paths, commits and checks plus independent supported behavior, no conflict. Negative requires two scoped project denials and no counterclaim."
                        if self.v10
                        else "Two scoped, unquoted disclosures of non-contribution without a conflicting personal claim. Source familiarity does not identify a contributor."
                    ),
                    verdict,
                )
            )
            projects.append(
                dict(
                    name=p["name"],
                    repo=p["repo"],
                    verdict=verdict,
                    evidence=unique([e for t in basis for e in t["ev"]]),
                )
            )
        verdicts = {p["verdict"] for p in projects}
        verdict = next(iter(verdicts)) if len(verdicts) == 1 else "Inconclusive"

        def skill(ts):
            assessed = [t for t in ts if t["level"] and not t.get("disputed")]
            best = max((t["level"] for t in assessed), default=None)
            return dict(
                level=best,
                evidence=unique([e for t in assessed if t["level"] == best for e in t["ev"]]),
            )

        skills = {a: skill(t for t in self.turns if t["area"] == a) for a in AREAS[:3]}
        jobs = [
            dict(requirement=r, **skill(t for t in self.turns if t["req"] == r))
            for r, _ in self.req
        ]
        for i, t in enumerate(self.turns, 1):
            heuristics.append(
                trace(
                    f"Turn {i} technical assessment",
                    str(t["checks"])[:600] or "no claims",
                    (
                        "Validate cited code and answer. Closed source contract or corroborated judgments with coverage checks. Fallback checks exact behavior and NLI >= 0.88. Unresolved repository abstains."
                        if self.v10
                        else "named literal/opposite operation, exact fact, NLI >= 0.88, or partial overlap >= 0.60 with 2 shared terms"
                    ),
                    t["status"],
                )
            )
        for a, item in skills.items():
            item["coverage"] = (
                "assessed"
                if item["level"]
                else (
                    "asked without sufficient evidence"
                    if any(t["area"] == a for t in self.turns)
                    else "unasked"
                )
            )
        for j in jobs:
            j["coverage"] = (
                "assessed"
                if j["level"]
                else (
                    "asked without sufficient evidence"
                    if any(t["req"] == j["requirement"] for t in self.turns)
                    else "unasked"
                )
            )
        if self.v10:
            heuristics.extend(system10.explain(self))
        summary = (
            f"{len(self.turns)} answers recorded. Overall ownership: {verdict}. "
            + "; ".join(f"{a.replace('_', ' ')} {v['coverage']}" for a, v in skills.items())
            + ". Each job requirement records its own coverage."
        )
        if self.v10:
            summary += " " + " ".join(
                f"{short(j['requirement'].split(':')[0],52)} was {j['coverage']}." for j in jobs
            )
            if any(t["disputed"] for t in self.turns):
                summary += " Conflicting accounts of the same question are excluded from the skill levels."
            if "Author" in verdicts:
                summary += " Authorship is an inference from the interview and edits, without identity authentication."
        return copy.deepcopy(
            dict(
                verdict=verdict,
                evidence=unique([e for p in projects for e in p["evidence"]]),
                summary=summary,
                projects=projects,
                skills=skills,
                job_fit=jobs,
                heuristics=heuristics,
            )
        )

    def rank(self, job_description, reports):
        req = requirements(safe_read(job_description.get("path")))
        rows = []
        for wrapper in reports:
            r = wrapper["report"]
            candidate = wrapper["candidate"]
            fit = {x["requirement"]: x for x in r.get("job_fit", [])}
            groups = {p: [fit.get(s, {}) for s, v in req if v == p] for p in ("must", "nice")}
            if not req:
                groups["must"] = list(fit.values())

            def evidence_level(x):
                return (
                    (x.get("level") or 0)
                    if {"answer", "code"} <= {e.get("type") for e in x.get("evidence", [])}
                    else 0
                )

            must = [evidence_level(x) for x in groups["must"]]
            nice = [evidence_level(x) for x in groups["nice"]]
            v = r.get("verdict", "Inconclusive")
            if v != "Inconclusive" and not {"answer", "code"} <= {
                e.get("type") for e in r.get("evidence", [])
            }:
                v = "Inconclusive"
            owner = {"Author": 1, "Inconclusive": 0, "Not Author": -1}.get(v, 0)
            # Stable evidence order; identity breaks exact ties for display only.
            key = (
                -sum(must),
                -owner,
                -sum(nice),
                -sum(
                    evidence_level(r.get("skills", {}).get(a, {}))
                    for a in ("understanding", "design_reasoning")
                ),
            )
            if self.v10:
                key = (-sum(bool(x) for x in must), *key)
            detail = next((x for x in groups["must"] if evidence_level(x)), {})
            moment = next(
                (e["turn"] for e in detail.get("evidence", []) if e["type"] == "answer"), None
            )
            reason = f"Report: {sum(bool(x) for x in must)}/{len(must)} must-haves evidenced, {sum(must)} total levels; ownership {v}."
            if moment:
                reason += (
                    f" Turn {moment} supports {short(detail['requirement'], 75).rstrip('.')}."
                )
            if self.v10:
                technical = -key[-1]
                reason += f" {sum(nice)} nice-to-have levels and {technical} understanding and design levels."
                if not moment and technical:
                    for area in ("understanding", "design_reasoning"):
                        item = r.get("skills", {}).get(area, {})
                        if evidence_level(item):
                            moment = next(
                                (e.get("turn") for e in item["evidence"] if e["type"] == "answer"),
                                None,
                            )
                            if moment:
                                reason += f" Turn {moment} supports {area.replace('_',' ')}."
                                break
            if v == "Inconclusive":
                reason += " Ownership remains open."
            rows.append((key, candidate, reason))
        rows.sort(key=lambda x: (x[0], x[1]))
        counts = Counter(r[0] for r in rows)
        return {
            "ranking": [
                {
                    "candidate": c,
                    "reason": s + (" Tied evidence; ordered by ID." if counts[k] > 1 else ""),
                }
                for k, c, s in rows
            ]
        }
