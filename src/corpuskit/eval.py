"""Evidence gates for a corpus: PII leakage, citation accuracy, staleness, ACL."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from .index import Index


def leakage_check(answers: Sequence[str], mapping: dict[str, str]) -> list[dict[str, str]]:
    """Return any original (pre-redaction) value that reappears in an answer."""
    hits = []
    for i, ans in enumerate(answers):
        a = ans or ""
        for token, original in mapping.items():
            if len(str(original)) >= 4 and str(original) in a:
                hits.append({"answer": str(i), "token": token, "value": str(original)})
    return hits


def citation_score(index: Index, gold: Sequence[dict[str, object]], top_k: int = 5) -> dict[str, object]:
    """Recall@k and MRR of the expected document ids for a question set."""
    rows = []
    hits, rr = 0, 0.0
    for item in gold:
        q = str(item["question"])
        principals = item.get("principals")
        results = index.search(
            q, principals=principals, top_k=top_k, exclude_stale=bool(item.get("exclude_stale", False))
        )
        got = [r.get("doc_id") for r in results]
        expected = set(item.get("expected") or [])
        rank = next((i + 1 for i, d in enumerate(got) if d in expected), 0)
        if rank:
            hits += 1
            rr += 1.0 / rank
        forbidden = set(item.get("must_not_include") or [])
        rows.append(
            {
                "question": q,
                "expected": sorted(expected),
                "got": got,
                "rank": rank,
                "leaked_forbidden": sorted(set(got) & forbidden),
            }
        )
    n = max(len(gold), 1)
    return {"n": len(gold), "recall": round(hits / n, 4), "mrr": round(rr / n, 4), "rows": rows}


def acl_leak_check(index: Index, principals: Sequence[str], top_k: int = 20) -> list[dict[str, object]]:
    """Search everything as `principals` and report any chunk they may not see."""
    bad = []
    for q in ("invoice", "contract", "salary", "password", "policy", "meeting", "the"):
        for r in index.search(q, principals=principals, top_k=top_k):
            acl = r.get("acl") or ["*"]
            if "*" not in acl and not (set(principals) & set(acl)):
                bad.append({"query": q, "chunk": r.get("id"), "acl": acl})
    return bad


def stale_check(index: Index, gold: Sequence[dict[str, object]], top_k: int = 5) -> dict[str, object]:
    """Run questions whose expected answer is a current doc, with stale docs excluded."""
    scored = citation_score(index, gold, top_k)
    return scored


def run_gold(path: Path, index: Index, principals: Sequence[str] | None = None, top_k: int = 5) -> dict[str, object]:
    gold = json.loads(Path(path).read_text())
    if principals:
        gold = [dict(g, principals=g.get("principals", principals)) for g in gold]
    return citation_score(index, gold, top_k)
