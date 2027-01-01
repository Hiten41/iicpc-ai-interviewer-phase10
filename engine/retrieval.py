"""Bounded semantic retrieval for human questions; all vectors come from local files."""

import re
from functools import lru_cache
from pathlib import Path
import os
from .evidence import Index
from .models import active


class QuestionIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        self.lex = Index(chunks, use_hints=True)
        self.vectors = None
        root = os.getenv("INTERVIEW_MODELS")
        self.model = None
        if (
            not root
            or not (Path(root) / "dense/model_quantized.onnx").is_file()
            or not 0 < len(chunks) <= 320
        ):
            return
        import numpy as np

        self.model = active("dense")
        texts = [" ".join([c.path, c.symbol, c.text, *c.facts]) for c in chunks]
        self.vectors = np.concatenate(
            [self.model.infer(texts[i : i + 16]) for i in range(0, len(texts), 16)]
        )
        self.queries = lru_cache(maxsize=80)(self._encode)

    def _encode(self, q):
        return self.model.infer([q])[0]

    def find(self, query, k=4, repo=None):
        if self.vectors is None or re.search(
            r"\b[A-Z][A-Z_0-9]{2,}\b|\w+\.(?:py|js|ts|cpp|go|java|rs|h)\b", query
        ):
            return self.lex.find(query, k, repo)
        scores = self.vectors @ self.queries(query)
        ranked = sorted(
            (i for i, c in enumerate(self.chunks) if repo is None or c.repo == repo),
            key=lambda i: (-float(scores[i]), self.chunks[i].key),
        )
        dense = [self.chunks[i] for i in ranked]
        lex = [c for c, _ in self.lex.find(query, len(dense), repo)]
        fused = {}
        for order in (lex, dense):
            for pos, c in enumerate(order, 1):
                fused[c.key] = fused.get(c.key, 0) + 1 / (60 + pos)
        ordered = sorted(dense, key=lambda c: (-fused[c.key], c.key))
        if ordered and k > 1:
            top = ordered[0]
            peer = next(
                (
                    c
                    for c in ordered[1:]
                    if c.repo == top.repo
                    and c.path != top.path
                    and c.symbol
                    and (c.symbol in top.links or top.symbol in c.links)
                ),
                None,
            )
            if peer:
                ordered.remove(peer)
                ordered.insert(1, peer)
        return [(c, fused[c.key]) for c in ordered[:k]]
