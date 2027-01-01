"""Opt-in verification overlay for Python. Preserve Phase 5 defaults."""

import os
import re
from .assessment import summarize
from .balanced import Grader as Balanced
from .concepts import assess
from .evidence import Chunk
from .judge import Finding
from .ondemand import lookup, SKIP


def linked(index, q):
    scopes = lookup(index, q)
    if not scopes:
        return []
    # Phase 5 chose only the longest explicitly named symbol. Prepend a unique,
    # explicitly requested caller when the import resolves to this exact source.
    main = scopes[0]
    words = set(re.findall(r"\b\w+\b", q))
    callers = []
    for word in sorted(words.intersection(index)):
        group = index[word]
        if len(group) != 1 or word == main["name"]:
            continue
        caller = group[0]
        for alias in caller["calls"]:
            mod, sym = caller["imports"].get(alias, ("", alias))
            if sym != main["name"]:
                continue
            matches = [
                s
                for s in index.get(sym, [])
                if (
                    ("/" + s["path"]).endswith("/" + mod + ".py")
                    if mod
                    else s["path"] == caller["path"]
                )
            ]
            if matches == [main]:
                callers.append(caller)
    if len(callers) == 1:
        return [callers[0], main]
    return scopes


def original(files, scopes):
    out = []
    for s in scopes:
        a, b = s["span"]
        if b - a >= 450 or a < 1:
            return []
        lines = files[s["path"]].splitlines()
        if b > len(lines) or (a >= 2 and lines[a - 2].lstrip().startswith("@")):
            return []
        out.append(dict(s, original="\n".join(lines[a - 1 : b])))
    return out


class Grader(Balanced):
    def __init__(self, system, repos):
        super().__init__(system, repos)
        self.policy = os.getenv("INTERVIEW_LIVE_POLICY", "0.99")
        self.last_analysis = None

    def review(self, card, answer, findings):
        self.last_analysis = None
        self.last_probe = {}
        q = card["question"]
        repo = card.get("repo")
        if repo not in self.paths or SKIP.search(answer) or len(q) > 600:
            return super().review(card, answer, findings)
        scopes = original(self.snapshots[repo], linked(self.paths[repo], q))
        # Only include reader dependencies used by the source specification.
        if scopes:
            requested = set(re.findall(r"\b\w+\b", q))
            scopes = scopes[:1] + [
                s
                for s in scopes[1:]
                if s["name"] in requested
                or (s["name"] in scopes[0]["calls"] and "ConfigParser(" in s["code"])
            ]
        analysis = assess(scopes, q, answer)
        self.last_analysis = analysis
        if not analysis:
            result = super().review(card, answer, findings)
            # Same-model token agreement alone cannot establish completeness.
            if result and self.last_probe.get("votes") and result.label == "supported":
                return Finding(
                    "insufficient",
                    answer,
                    None,
                    "",
                    "no verified coverage rule for the proposed model grade",
                )
            return result
        label = analysis["label"]
        self.last_probe = dict(
            symbol=scopes[0]["name"], paths=[s["path"] for s in scopes], direct=label, votes=[]
        )
        if label == "insufficient":
            if summarize(findings) in ("personal", "proposal", "irrelevant"):
                return None
            return Finding(label, answer, None, "", "no material assertion could be established")
        chunks = []
        for s in scopes:
            a, b = s["span"]
            path = s["path"]
            chunk = Chunk(repo, path, a, b, "", s["original"], (), ())
            evidence = self.system.ledger.sources.setdefault((repo, path), {})
            lines = dict(enumerate(chunk.text.splitlines(), a))
            if any(i in evidence and evidence[i].removesuffix("\r") != v for i, v in lines.items()):
                return Finding("insufficient", answer, None, "", "snapshot mismatch")
            evidence.update(lines)
            if not self.system.ledger.permits(dict(chunk.ref, quote=chunk.text)):
                return Finding("insufficient", answer, None, "", "source range not verified")
            chunks.append(chunk)
        reason = {
            "supported": "covered all required source relations",
            "contradicted": "source conflict with "
            + next((c["text"] for c in analysis["claims"] if c["support"] == "contradicted"), ""),
            "partial": "unverified extra assertion or missing " + ", ".join(analysis["missing"]),
        }[label]
        paths = analysis["specification"]["paths"]
        terminal = paths[0]["terminal_line"] if paths else None
        lines = chunks[0].text.splitlines()
        witness = (
            lines[terminal - chunks[0].start].strip()
            if terminal and chunks[0].start <= terminal < chunks[0].start + len(lines)
            else ""
        )
        if not witness:
            witness = next(
                (v.strip() for v in lines if v.strip().startswith(("if ", "return ", "raise "))), ""
            )
        return Finding(label, answer, chunks[0], witness, reason, tuple(chunks))
