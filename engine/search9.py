"""Question-first retrieval. Expansion proposes candidates, never facts."""

import time, re, math, os
from collections import Counter
from functools import lru_cache
from pathlib import Path
from .index9 import build, terms
from .ground8 import span, digest, certify
from .models import active

ALIASES = [
    "fallback default absent missing lookup key",
    "discard delete remove pop exclude skip",
    "string text encode decode bytes unicode character",
    "blank whitespace indentation strip trim",
    "exception raise error invalid fail reject",
    "append insert add end push",
    "directory path parent file segment",
    "join concatenate combine separator",
    "sequence list iterable iteration walk yield generator",
    "dictionary mapping pairs keys values",
    "case lowercase capitalization upper",
    "boundary threshold limit count length maximum",
    "callback callable listener hook invoke",
    "cache recency recent eviction",
    "substitute substitution replace convert transform",
    "repeated duplicate unique distinct seen",
    "ordered order sort first last",
    "counter decrement remaining pending completion",
]


def intent(q):
    t = set(terms(q))
    segments = re.split(
        r"[,?;]|\b(?:and|when|versus|then|unless|before|after)\b", q, flags=re.I
    )
    return dict(
        parts=[p.strip() for p in segments if p.strip()][:8],
        terms=sorted(t),
        expansion=sorted(
            set().union(*(set(terms(s)) for s in ALIASES if t.intersection(terms(s))))
            - t
        )[:36],
    )


def order(scores):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def rank(scores):
    return {i: pos for pos, i in enumerate(order(scores), 1) if scores[i] > 0}


class Search(dict):
    def __init__(self, repo, files, base=None, deadline=None, dense=True):
        super().__init__(base or {})
        self.repo, self.files = repo, files
        end = deadline or time.monotonic() + 240
        self.docs, self.stats = build(repo, files, end)
        self.vectors = None
        self.encoder = None
        self.df = Counter(w for d in self.docs for w in d["terms"])
        self.avg = (
            sum(sum(d["terms"].values()) for d in self.docs) / max(1, len(self.docs))
            or 1
        )
        root = os.environ.get("INTERVIEW_MODELS")
        t = time.monotonic()
        self.stats.update(
            dense=(
                "disabled by configuration"
                if not dense
                else "no local encoder or no chunks"
            ),
            embedded=0,
        )
        if (
            dense
            and root
            and self.docs
            and (Path(root) / "dense/model_quantized.onnx").is_file()
        ):
            try:
                import numpy as np

                self.encoder = active("dense")
                blocks = []
                for pos in range(0, len(self.docs), 16):
                    if time.monotonic() >= end:
                        break
                    blocks.append(
                        self.encoder.infer(
                            [v["semantic"] for v in self.docs[pos : pos + 16]]
                        )
                    )
                if blocks:
                    self.vectors = np.concatenate(blocks)
                    self.stats.update(
                        embedded=len(self.vectors),
                        dense=(
                            "all"
                            if len(self.vectors) == len(self.docs)
                            else "partial time budget, lexical for remainder"
                        ),
                    )
                else:
                    self.stats.update(dense="time budget exceeded before embedding")
            except Exception as e:
                self.stats.update(dense="encoder unavailable " + type(e).__name__)
        self.stats["embedding_seconds"] = time.monotonic() - t
        self.query = lru_cache(maxsize=64)(self._query)
        self.bundle = lru_cache(maxsize=32)(self._bundle)

    def _query(self, q):
        t = time.monotonic()
        plan = intent(q)
        n = len(self.docs)
        start = time.monotonic()
        sim = [0.0] * n
        error = None
        if self.vectors is not None:
            try:
                vals = self.vectors @ self.encoder.infer([q])[0]
                sim[: len(vals)] = [float(x) for x in vals]
            except Exception as exc:
                error = type(exc).__name__
        encoded = time.monotonic() - start

        def bm(d):
            tf = d["terms"]
            k = 1.3 * (0.25 + 0.75 * sum(tf.values()) / self.avg)

            def group(words):
                return sum(
                    math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    * tf[w]
                    * 2.3
                    / (tf[w] + k)
                    for w in words
                    if w in tf
                )

            x = group(plan["terms"])
            return x, x + 0.23 * group(plan["expansion"])

        pairs = [bm(d) for d in self.docs]
        lex = [x for x, y in pairs]
        extended = [y for x, y in pairs]
        dl = rank(sim)
        ll = rank(lex)
        el = rank(extended)

        def rrf(m, i):
            return 13 / (12 + m[i]) if i in m else 0

        def fuse(lexrank):
            return [0.44 * rrf(lexrank, i) + 0.56 * rrf(dl, i) for i in range(n)]

        mix = fuse(el)
        plain = fuse(ll)
        names = set(re.findall(r"[a-zA-Z_]\w*(?:\.\w+)*", q))
        extra = [0.0] * n
        for i in order(mix)[:8]:
            for j, role in self.docs[i]["links"]:
                extra[j] = max(
                    extra[j],
                    mix[i] * (0.08 if role in ("call", "return-call") else 0.035),
                )
        scores = []
        for i, d in enumerate(self.docs):
            exact = d["qual"] in names and (
                "." in d["qual"]
                or "_" in d["name"]
                or len(d["name"]) > 5
                or re.search(r"\b" + re.escape(d["name"]) + r"\s*\(", q)
            )
            shape = (
                0.45 if d["kind"] == "module" else 0.62 if d["kind"] == "class" else 1
            )
            overlap = sum(
                bool(set(terms(v)) & d["terms"].keys()) for v in plan["parts"]
            ) / max(1, len(plan["parts"]))
            scores.append(
                (1.4 if exact else 0)
                + shape * (mix[i] + 0.2 * sim[i] + extra[i] + 0.05 * overlap)
            )
        return dict(
            plan=plan,
            lex=lex,
            dense=sim,
            fused=plain,
            expanded=mix,
            final=scores,
            encode_seconds=encoded,
            search_seconds=time.monotonic() - t,
            query_error=error,
        )

    def search(self, q, mode="final", answer=None):
        r = self.query(q)
        scores = r[mode]
        ids = [i for i in order(scores) if scores[i] > 0]
        if answer and len(ids) > 1:
            # Bound answer influence to the ordering of the secondary tail.
            ts = set(terms(answer[:650]))
            ids = (
                ids[:1]
                + sorted(
                    ids[1:10],
                    key=lambda i: -(
                        scores[i]
                        + 0.035
                        * len(ts & self.docs[i]["terms"].keys())
                        / max(1, len(ts))
                    ),
                )
                + ids[10:]
            )
        return ids

    def _bundle(self, q, mode="final"):
        r = self.query(q)
        ids = self.search(q, mode)
        t = time.monotonic()
        info = dict(
            plan=r["plan"],
            top=[],
            confidence=0.0,
            ambiguous=True,
            dependencies=[],
            ranges=[],
            skipped=[],
            encode_seconds=r["encode_seconds"],
            search_seconds=r["search_seconds"],
            query_error=r["query_error"],
        )
        scopes = []
        if ids:
            scores = r[mode]
            if (
                mode == "final"
                and not r["lex"][ids[0]]
                and r["dense"][ids[0]] < 0.23
                and scores[ids[0]] < 1.4
            ):
                info["skipped"].append(
                    [
                        self.docs[ids[0]]["uid"],
                        "no lexical match and weak dense evidence",
                    ]
                )
                info["expansion_seconds"] = time.monotonic() - t
                return [], info
            best = ids[0]
            top = self.docs[best]
            info["top"] = [
                dict(uid=self.docs[i]["uid"], score=scores[i]) for i in ids[:5]
            ]
            gap = scores[best] - (scores[ids[1]] if len(ids) > 1 else 0)
            info.update(
                confidence=round(gap / max(0.001, scores[best]), 5),
                ambiguous=gap < 0.12,
            )
            choices = [(best, "root")]
            if info["ambiguous"] and len(ids) > 1:
                choices.append((ids[1], "alternative"))
            if mode == "final":
                links = sorted(
                    top["links"],
                    key=lambda pair: (
                        {"return-call": 0, "call": 1, "attribute": 2, "caller": 3}[
                            pair[1]
                        ],
                        -scores[pair[0]],
                    ),
                )
                choices += links[:6]
                for j, kind in links[:2]:
                    if kind in ("call", "return-call"):
                        choices.extend(
                            (k, "second hop")
                            for k, v in self.docs[j]["links"]
                            if v in ("call", "return-call")
                        )
            if info["ambiguous"]:
                choices.extend((i, "alternative") for i in ids[2:4])
            seen = set()
            remaining = 2090
            for i, kind in choices:
                if i in seen or len(scopes) >= 5:
                    continue
                seen.add(i)
                d = self.docs[i]
                a, b = d["span"]
                code = d["code"]
                # If a selected scope is long, keep a bounded source window. Never
                # present a partial window as an executable function or a proof.
                if (len(code) + 1 > remaining or b - a >= 450) and remaining >= 420:
                    rows = self.files[d["path"]].splitlines()
                    words = set(r["plan"]["terms"])
                    center = max(
                        range(a, b + 1),
                        key=lambda n: len(words.intersection(terms(rows[n - 1]))),
                    )
                    start = max(a, center - 4)
                    stop = min(b, start + 18)
                    while (
                        stop >= center
                        and len("\n".join(rows[start - 1 : stop])) > remaining - 120
                    ):
                        stop -= 1
                    if stop >= center:
                        a, b = start, stop
                        snippet = "\n".join(rows[a - 1 : b])
                        code = (
                            "# Partial excerpt of "
                            + d["qual"]
                            + "\n# "
                            + snippet.replace("\n", "\n# ")
                            + "\npass"
                        )
                        d = dict(d, code=code, span=(a, b), kind="region")
                        info["skipped"].append([d["uid"], "partial source window"])
                if not code or len(code) + 1 > remaining or b - a >= 450:
                    info["skipped"].append([d["uid"], "context bound"])
                    if i == best:
                        break
                    continue
                ref = span(self.repo, d["path"], a, b, self.files)
                if (
                    not ref
                    or ref["file_sha256"] != d["sha256"]
                    or not certify(self.repo, self.files, ref)
                ):
                    info["skipped"].append([d["uid"], "failed validation"])
                    if i == best:
                        break
                    continue
                if kind not in ("root", "alternative"):
                    info["dependencies"].append([d["uid"], kind])
                info["ranges"].append(dict(uid=d["uid"], kind=kind, ref=ref))
                scopes.append(d)
                remaining -= len(code) + 1
        info["expansion_seconds"] = time.monotonic() - t
        return scopes, info

    def select(self, q):
        scopes, meta = self.bundle(q)
        if any(digest(self.files.get(d["path"], "")) != d["sha256"] for d in scopes):
            return []
        return scopes
