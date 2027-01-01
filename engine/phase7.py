"""Isolated behavior experiment, loaded only by explicit configuration."""

import os
from .verification import Grader as Proof
from .assessment import MODAL, SELF, summarize
from .ondemand import SKIP
from .behavior import analyze
from .slices import specification
from .alignment import grade
from .evidence import Chunk
from .judge import Finding


class Grader(Proof):
    def __init__(self, system, repos):
        super().__init__(system, repos)
        self.cache = {}
        self.last_behavior = None

    def review(self, card, answer, findings):
        self.last_behavior = None
        prior = super().review(card, answer, findings)
        q, repo = card["question"], card.get("repo")
        if (
            prior
            or self.last_analysis
            or repo not in self.paths
            or len(q) > 600
            or SKIP.search(answer)
            or SELF.search(answer)
            or MODAL.search(answer)
            or summarize(findings) in ("personal", "proposal")
            or any(c.get("question") == q for c in self.system.cards)
        ):
            return prior

        def unknown(reason):
            self.last_behavior = dict(label="insufficient", reason=reason)
            return Finding("insufficient", answer, None, "", reason)

        files = self.snapshots[repo]
        arm = os.getenv("INTERVIEW_BEHAVIOR_ARM", "D")
        if arm not in ("C", "D", "E"):
            raise ValueError("unknown behavior arm")
        try:
            if (repo, q) not in self.cache:
                graph = analyze(repo, files, self.paths[repo], q)
                if graph is None:
                    if not self.last_probe:
                        return prior
                    return unknown("definition unavailable or decorated")
                spec = specification(graph, q)
                if len(self.cache) >= 24:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[repo, q] = (graph, spec)
            graph, spec = self.cache[repo, q]
            analysis = grade(spec, answer, arm, self.system.model)
        except (
            SyntaxError,
            ValueError,
            TypeError,
            OverflowError,
            RecursionError,
            KeyError,
            IndexError,
        ) as exc:
            return unknown("analysis unavailable: " + type(exc).__name__ + " " + str(exc)[:120])
        self.last_behavior = dict(analysis, graph=graph, specification=spec, arm=arm)
        label = analysis["label"]
        if label == "insufficient":
            if summarize(findings) == "irrelevant" and not analysis["conflicts"]:
                return prior
            return Finding(label, answer, None, "", analysis["reason"])
        chunks = []
        for source in [graph] + [graph["helpers"][k] for k in spec["helpers"]]:
            path = source["file"]
            start, end = source["start_line"], source["end_line"]
            text = "\n".join(files[path].splitlines()[start - 1 : end])
            chunk = Chunk(repo, path, start, end, "", text, (), ())
            known = self.system.ledger.sources.setdefault((repo, path), {})
            lines = dict(enumerate(text.splitlines(), start))
            if any(i in known and known[i].removesuffix("\r") != v for i, v in lines.items()):
                return unknown("snapshot mismatch")
            known.update(lines)
            if not self.system.ledger.permits(dict(chunk.ref, quote=text)):
                return unknown("unverified source range")
            chunks.append(chunk)
        hits = analysis["conflicts"] or [i for c in analysis["claims"] for i in c["supported"]]
        fact = spec["requirements"][hits[0]]["source"]
        focus = next(
            x for x in chunks if x.path == fact["file"] and x.start <= fact["start_line"] <= x.end
        )
        witness = focus.text.splitlines()[fact["start_line"] - focus.start].strip()
        return Finding(label, answer, focus, witness, analysis["reason"], tuple(chunks))
