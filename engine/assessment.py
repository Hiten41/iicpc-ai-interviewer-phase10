"""Bind source verification to the question. The public harness schema stays in interviewer.py."""

import re
import os
from functools import lru_cache

from .evidence import clean, short
from .predicates import guard_facts
from .judge import PROPOSAL, REASON, Finding, assess, atoms, tokens

GENERIC = set(
    "input output observed behavior observable caller result this here code any have project value detail happens what which explain current return function implementation component confirm design question example operation work part should source see technical does when wait".split()
)
QUOTED = re.compile(
    r"\b(?:said|quoted?|colleague|someone else|according to|if I|suppose|pretend)\b|[“”\"]", re.I
)
SELF = re.compile(
    r"\b(?:I (?:personally )?(?:worked on|was the (?:one|person|developer) who (?:wrote|implemented|built)|wrote|built|implemented|authored|created|added|contributed)|my (?:change|contribution))\b",
    re.I,
)
MODAL = re.compile(r"\b(?:I|we) (?:would|could|might|propose|suggest|recommend)\b", re.I)
FILLER = re.compile(
    r"^(?:(?:well|um|uh|if I (?:remember|recall) correctly|as far as I remember|I think that|my understanding is that)[,\s]+)+",
    re.I,
)
IDENTITY = re.compile(
    r"^(?:My name is |I studied at |I attend |My college is )[^.!?]{1,100}[.!?]\s*", re.I
)
PATH = re.compile(r"\b[\w./-]+\.(?:py|cpp|hpp|js|ts|go|java|rs|rb|c|h)\b", re.I)
LABEL = {
    "supported": "correct",
    "partial": "partially_correct",
    "contradicted": "incorrect",
    "proposal": "hypothetical",
    "personal": "unverifiable_contribution",
    "irrelevant": "irrelevant",
    "insufficient": "unsupported",
}


def phase():
    return os.getenv("INTERVIEW_EVIDENCE_ARM", "F")


def facets(text):
    return tokens(text) - GENERIC


def bounded_atoms(text, atomic=True):
    text = IDENTITY.sub("", text)
    text = FILLER.sub("", text)
    if not clean(text) or len(text) > 2800:
        return []
    if atomic and phase() in {"D", "E", "F"}:
        text = re.sub(
            r",\s*(?=(?:sums?|averages?|returns?|writes?|stores?)\b)|\s+and\s+(?=(?:returns?|sums?|averages?|writes?|stores?|increments?|deletes?|persists?)\b)",
            ". ",
            text,
            flags=re.I,
        )
    if phase() == "F":
        all_parts = atoms(text, atomic, bounded=False)
        if len(all_parts) > 5 or any(len(" ".join(a.split())) > 460 for a in all_parts):
            return []
    parts = atoms(text, atomic)
    if len(parts) > 1:
        parts = [a for a in parts if not re.fullmatch(r"returns? (?:it|the result)[.!]?", a, re.I)]
    return [
        a for a in parts if not re.fullmatch(r"(?:I think|I guess|perhaps|maybe)[.!?]*", a, re.I)
    ]


def relevant(question, atom, finding, anchor):
    if not finding.chunk:
        return False
    paths = PATH.findall(question)
    if paths and not any(
        finding.chunk.path == p or finding.chunk.path.endswith("/" + p) for p in paths
    ):
        return False
    asked = facets(question)
    named = set(re.findall(r"\b[A-Z][A-Z_0-9]{2,}\b", finding.witness))
    if named and not (named & set(re.findall(r"\b[A-Z][A-Z_0-9]{2,}\b", question))):
        if not (asked & (facets(finding.witness) - set.union(set(), *(tokens(n) for n in named)))):
            return False
    return bool(
        asked & (facets(atom) | facets(finding.witness))
        or anchor
        and anchor.key == finding.chunk.key
        and (not asked or facets(anchor.label) & asked)
        and not named
    )


@lru_cache(maxsize=4096)
def observations(text):
    """Small explicit guard/outcome pairs. Avoid inferring a branch across an intervening statement."""
    facts = []
    for m in re.finditer(
        r"(?m)^[ \t]*(?:else\s+)?if\s*\(?([^\n{};]{2,95}?)(?:\)\s*\{?|:|\s*\{)\s*\n\s*(return|raise|throw|break|continue|yield)\b([^\n;{}]{0,85})",
        text,
    ):
        condition = m[1].strip().rstrip(")")
        if not clean(condition) or any(x in condition for x in ("//", "#", "/*")):
            continue
        result = m[3].strip().strip("()")
        for op, word in [
            ("!==", " differs from "),
            ("!=", " differs from "),
            (">=", " is at least "),
            ("<=", " is at most "),
            ("===", " equals "),
            ("==", " equals "),
        ]:
            condition = condition.replace(op, word)
        verb = {
            "return": "returns",
            "break": "stops the loop",
            "continue": "skips this iteration",
            "raise": "raises",
            "throw": "throws",
            "yield": "yields",
        }[m[2]]
        facts.append(short(f"When {condition}, the code {verb} {result}."))
    return tuple(dict.fromkeys(facts))


def corroborated_claim(question, atom, refs, model, anchor):
    """Require agreement between a readable source annotation and the executable text alone."""
    candidates = []
    for c in refs:
        if not c.hints or re.search(r"(?:^|/)(?:tests?|docs?)(?:/|\.)|_test\.", c.path, re.I):
            continue
        code = "\n".join(line.split("//", 1)[0].split(" #", 1)[0] for line in c.text.splitlines())
        code = code[:640]
        if not clean(code) or not re.search(r"(?:return|throw|raise|if|yield|break|=|\w\()", code):
            continue
        for hint in c.hints:
            score = len(facets(atom) & facets(hint)) + len(facets(question) & facets(hint))
            if score >= 2:
                candidates.append((score, hint, code, c))
    candidates.sort(key=lambda row: (-row[0], row[3].key, row[1]))
    for _, hint, code, c in candidates[:2]:
        probe = Finding("supported", atom, c, hint, "")
        if not relevant(question, atom, probe, anchor):
            continue
        natural, executable = model.infer([(hint, atom), (code, atom)])
        for key, label in (("entailment", "supported"), ("contradiction", "contradicted")):
            if min(natural[key], executable[key]) >= 0.92:
                # Cite the executable lines. The comment acts as a second check only.
                return Finding(
                    label,
                    atom,
                    c,
                    short(code, 180),
                    f"annotation and code-only {key}: {natural[key]:.3f}, {executable[key]:.3f}",
                )
    return None


def planned_change(atom):
    """Recognize first-person engineering plans separately from implementation evidence."""
    action = re.match(
        r"^(?:I|we)(?: would| could| might|['’]d) (add|replace|change|switch|test|compare|"
        r"benchmark|measure|use|introduce|remove|provide|offer|store|cache|implement|expose|"
        r"refactor|validate|widen|cap|extend|support|return|sort|copy|track)\s+(.+)",
        atom,
        re.I,
    )
    if (
        not action
        or QUOTED.search(atom)
        or re.match(r"(?:that|whether|my guess|the word)\b", action[2], re.I)
    ):
        return False
    return bool(
        re.search(
            r"\b(?:tests?|benchmarks?|implementations?|counters?|algorithms?|rates?|inputs?|outputs?|"
            r"callers?|records?|arrays?|batches?|elements?|indices|options?|parameters?|indexes|"
            r"precision|cache|memory|throughput|latency|arithmetic|threads?|workloads?|"
            r"interfaces?|types?|modes?|methods?|functions?|keys?|values?|copies|sorting|sorted)\b",
            action[2],
            re.I,
        )
    )


def judge_claim(question, atom, refs, model, anchor):
    if SELF.search(atom) and not QUOTED.search(atom):
        # Personal identity has no trusted link to source authors in the official input.
        if not re.search(r"\b(?:because|by|which|that|so)\b", atom, re.I):
            return Finding(
                "personal", atom, raw="self-report has no authenticated identity witness"
            )
    if (
        refs
        and MODAL.search(atom)
        and not QUOTED.search(atom)
        and re.search(
            r"\b(?:would|could|might|propose|suggest|recommend)\s+(?:add|replace|use|move|expose|make|change|switch|introduce|store|offer|keep|cache|reject|limit|validate|wrap|allow|test|separate|return|run|track|split|pass|provide|extend|check|log|measure|record|include|implement|avoid|maintain|compare|remove|cap|enforce|handle|prefer)\b",
            atom,
            re.I,
        )
        and (facets(atom) & (facets(question) | facets(refs[0].text)) or REASON.search(atom))
    ):
        return Finding("proposal", atom, refs[0], raw="proposed mechanism; outcome untested")
    if phase() == "F":
        from .conditional import check

        branch = check(question, atom, refs)
        if branch is not None:
            return branch
        if refs and planned_change(atom):
            return Finding(
                "proposal", atom, refs[0], raw="explicit proposal; technical effect unverified"
            )
        from .semantics import FAMILY, compatible_claim, operations

        asks_aggregate = re.search(r"\b(?:combin\w*|aggregat\w*|estimat\w*)\b", question, re.I)
        mutation = re.search(
            r"\b(?:increment\w*|saturat\w*|remov\w*|delet\w*|enqueue\w*|(?:stays?|remains?) at|capped at)\b",
            atom,
            re.I,
        )
        if asks_aggregate and mutation and not operations(atom) & FAMILY:
            return Finding(
                "irrelevant",
                atom,
                raw="describes a mutation or limit outside the requested aggregation",
            )
        if re.fullmatch(
            r"(?:I )?(?:don't know|do not know|(?:can't|cannot|don't) (?:recall|remember)|not sure)[.!?]*",
            atom,
            re.I,
        ):
            return Finding("insufficient", atom, raw="no technical assertion")
        verified = compatible_claim(question, atom, refs)
        if verified is not None:
            return verified
    if phase() in {"D", "E", "F"} and model and refs and not PROPOSAL.search(atom):
        from .bundle import build, choose
        from .semantics import nli_relation

        result = nli_relation(question, atom, build(choose(refs, question)[0]), model)
        if result:
            return result
    # Require both the exception identity and the direction of the guard.
    raised = re.search(r"\b(?:throws?|raises?)\s+(?:an? |the )?([\w.]+)", atom, re.I)
    if (
        raised
        and not MODAL.search(atom)
        and not re.search(
            r"\b(?:always|unless|instead|never|not (?:raise|throw)|no exception)\b", atom, re.I
        )
    ):
        for c in refs:
            for fact in c.facts:
                condition, _, name = fact.partition(", the code throws the exception ")
                if not name or name.rstrip(".") != raised[1]:
                    continue
                matches = facets(condition) & facets(question)
                if len(matches) < 2:
                    continue
                if re.search(r"\b(?:changes|differs from)\b", condition, re.I):
                    direction = re.search(
                        r"\b(?:changes?|differs?|different|mismatch|loses?|not (?:preserve|equal|match)|unequal)\b",
                        atom,
                        re.I,
                    )
                    if not direction or re.search(
                        r"\b(?:not change|not differ|unchanged|identical)\b", atom, re.I
                    ):
                        continue
                elif len(facets(condition) & facets(atom)) < 2:
                    continue
                probe = Finding(
                    "supported", atom, c, fact, "exception type and triggering predicate"
                )
                if relevant(question, atom, probe, anchor):
                    return probe
    found = assess(atom, refs, model)
    if phase() == "F" and found.label == "supported" and found.raw != "named literal":
        from .bundle import build

        if not found.chunk or not build(found.chunk).complete:
            return Finding("insufficient", atom, raw="decisive scope incomplete")
    if found.label in {"supported", "partial", "contradicted", "proposal"} and not relevant(
        question, atom, found, anchor
    ):
        if found.label == "supported":
            return Finding(
                "irrelevant",
                atom,
                found.chunk,
                found.witness,
                "verified fact outside question intent",
            )
        found = Finding("insufficient", atom, raw="candidate observation outside question intent")
    if found.label in {"insufficient", "partial"} and model:
        candidates = [
            (fact, c)
            for c in refs
            for fact in (
                *guard_facts(c.text),
                *observations(c.text),
                *(x for x in c.facts if x.startswith("When ")),
            )
            if facets(fact) & facets(atom) and facets(question) & (facets(fact) | facets(atom))
        ]
        candidates = sorted(candidates, key=lambda pair: -len(facets(pair[0]) & facets(atom)))[:3]
        if candidates:
            scores = model.infer([(f, atom) for f, _ in candidates])
            for (fact, c), s in zip(candidates, scores):
                label = max(s, key=s.get)
                if (
                    label in {"entailment", "contradiction"}
                    and s[label] >= 0.92
                    and not PROPOSAL.search(atom)
                ):
                    probe = Finding(
                        "supported" if label == "entailment" else "contradicted",
                        atom,
                        c,
                        fact,
                        f"guard and immediate outcome; {label}={s[label]:.4f}",
                    )
                    if relevant(question, atom, probe, anchor):
                        return probe
    if phase() != "F" and found.label == "insufficient" and model and not PROPOSAL.search(atom):
        corroborated = corroborated_claim(question, atom, refs, model, anchor)
        if corroborated:
            return corroborated
    if (
        MODAL.search(atom)
        and (
            REASON.search(atom)
            or re.search(
                r"\bto (?:check|test|measure|detect|prevent|reduce|avoid|make|distinguish|ensure|catch|control|report|explain|keep|retain)\b",
                atom,
                re.I,
            )
        )
        and refs
        and facets(atom) & (facets(question) | facets(refs[0].text))
    ):
        return Finding(
            "proposal", atom, refs[0], raw="stated alternative; effectiveness unverified"
        )
    if found.label == "insufficient" and anchor and len(facets(question)) >= 2:
        # A concrete fact about another operation is not a response to this question.
        if not (facets(atom) & facets(question)) and not PROPOSAL.search(atom):
            for c in refs:
                if (
                    c.key != anchor.key
                    and not (facets(question) & facets(c.symbol))
                    and len(facets(atom) & facets(c.text)) >= 3
                    and not (facets(atom) & facets(anchor.text))
                ):
                    return Finding(
                        "irrelevant", atom, c, raw="distinct source topic and no question terms"
                    )
    return found


def verify_scope(findings, question, ledger):
    """A full technical grade must have complete, locally inspected evidence for every supporting claim."""
    from .bundle import build
    from .semantics import operations, FAMILY

    for f in findings:
        if f.label not in {"supported", "contradicted"}:
            continue
        if not f.chunk or not all(
            ledger.permits(dict(c.ref, quote=c.text)) for c in (f.inspected or (f.chunk,))
        ):
            f.label = "insufficient"
            f.raw = "source quotation failed validation"
            continue
        if not f.inspected and f.raw != "named literal":
            scope = build(f.chunk)
            if not scope.complete:
                f.label = "insufficient"
                f.raw = "source scope incomplete"
    if re.search(r"\b(?:combine|aggregation|aggregate)\w*\b", question, re.I):
        if (
            findings
            and all(f.label == "supported" for f in findings)
            and all(operations(f.atom) and not (operations(f.atom) & FAMILY) for f in findings)
        ):
            findings[0].label = "partial"
            findings[0].raw = "verified constituent operation; requested aggregation missing"


def summarize(findings):
    labels = {f.label for f in findings}
    if "contradicted" in labels:
        return "partial" if "supported" in labels else "contradicted"
    if "supported" in labels:
        return "partial" if labels & {"partial", "insufficient", "irrelevant"} else "supported"
    return next(
        (l for l in ("partial", "proposal", "personal", "irrelevant") if l in labels),
        "insufficient",
    )


def claim_trace(f, question, anchor):
    positive = f.label in {"supported", "partial"}
    return dict(
        text=f.atom,
        label=LABEL[f.label],
        question_relevance=(
            "off_topic"
            if f.label == "irrelevant"
            else "related" if relevant(question, f.atom, f, anchor) else "undetermined"
        ),
        supporting=[c.ref for c in (f.inspected or (f.chunk,))] if positive and f.chunk else [],
        contradicting=(
            [c.ref for c in (f.inspected or (f.chunk,))]
            if f.label == "contradicted" and f.chunk
            else []
        ),
        reason=f.raw or f.witness or "no verified witness",
        uncertainty=(
            "limited to cited proposition"
            if f.label in {"supported", "contradicted"}
            else "unresolved"
        ),
    )


def scoped_refs(index, question, atom, repo, refs):
    # Answer terms can disambiguate candidates only within a question-retrieved pool.
    if not refs:
        return []
    # A unique, explicitly named implementation is more specific than a lexical hit.
    names = set(re.findall(r"\b(?:[a-z]+[A-Z][\w]*|[A-Za-z]+_[A-Za-z_]\w*)\b", question))
    if names:
        matches = {
            (c.repo, c.path, c.function.start): c
            for c in index.chunks
            if c.function and c.function.name in names and c.repo == repo
        }
        if len(matches) == 1:
            named = next(iter(matches.values()))
            refs = [named, *(c for c in refs if c.key != named.key)]
    pool = index.find(question, 8, repo)
    if re.search(r"\b(?:throws?|raises?|exception)\b", atom, re.I):
        branches = [
            c
            for c in index.chunks
            if c.repo == refs[0].repo
            and any(", the code throws the exception " in fact for fact in c.facts)
            and facets(question) & facets(c.text + " ".join(c.facts))
        ]
        for c in sorted(
            branches, key=lambda x: -len(facets(question + " " + atom) & facets(" ".join(x.facts)))
        )[:2]:
            pool.insert(0, (c, 1.0))
    winners = {c.key: s for c, s in index.find(atom, 5, repo)}
    secondary = sorted(pool, key=lambda t: (-winners.get(t[0].key, 0), -t[1], t[0].key))
    selected = list(refs[:2])
    for c, _ in [*secondary, *pool]:
        if all(c.key != old.key for old in selected):
            selected.append(c)
        if len(selected) >= 5:
            break
    return selected
