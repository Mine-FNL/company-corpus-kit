"""A tiny BM25 index with per-chunk ACLs and stale-document exclusion.

It is deliberately dependency-free: it is the retrieval oracle the evals run
against, and a reference implementation a real vector store can replace.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _WORD.findall((text or "").lower())


class Index:
    def __init__(self, chunks: Sequence[dict[str, object]]) -> None:
        self.chunks = list(chunks)
        self._tf = [Counter(tokenize(str(c.get("text") or ""))) for c in self.chunks]
        self._len = [sum(t.values()) for t in self._tf]
        self.avg = (sum(self._len) / len(self._len)) if self._len else 0.0
        df: Counter = Counter()
        for tf in self._tf:
            for w in tf:
                df[w] += 1
        n = max(len(self.chunks), 1)
        self._idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    @classmethod
    def load(cls, path: Path) -> Index:
        chunks = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        return cls(chunks)

    def _allowed(self, chunk: dict[str, object], principals: Iterable[str] | None) -> bool:
        acl = chunk.get("acl") or ["*"]
        if principals is None:
            return True
        p = set(principals)
        return "*" in acl or bool(p & set(acl))

    def search(
        self, query: str, principals: Iterable[str] | None = None, top_k: int = 5, exclude_stale: bool = False
    ) -> list[dict[str, object]]:
        q = tokenize(query)
        scored = []
        k1, b = 1.5, 0.75
        for i, chunk in enumerate(self.chunks):
            if exclude_stale and chunk.get("status") == "superseded":
                continue
            if not self._allowed(chunk, principals):
                continue
            tf = self._tf[i]
            score = 0.0
            for w in q:
                f = tf.get(w, 0)
                if not f:
                    continue
                score += (
                    self._idf.get(w, 0.0) * (f * (k1 + 1)) / (f + k1 * (1 - b + b * self._len[i] / (self.avg or 1)))
                )
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda s: -s[0])
        out = []
        for score, chunk in scored[:top_k]:
            hit = dict(chunk)
            hit["score"] = round(score, 4)
            out.append(hit)
        return out
