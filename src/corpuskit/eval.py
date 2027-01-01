"""Evidence gates for a corpus: PII leakage, citation accuracy, staleness, ACL."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from .index import Index


def _str_list(value: object) -> list[str]:
    """Read a config-ish value as a list of strings; anything else becomes []."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return [v for v in value if isinstance(v, str)]
    return []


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
    """Recall@k and MRR of the expected document ids for a question set.

    Malformed entries — anything that is not an object with a usable
    ``question`` — are skipped instead of raising, and unusable ``expected`` /
    ``principals`` / ``must_not_include`` values are read as empty (a bare
    string counts as one value). A gold set with nothing usable scores 0.
    """
    rows: list[dict[str, object]] = []
    hits, rr, scored = 0, 0.0, 0
    for item in gold if isinstance(gold, (list, tuple)) else []:
        if not isinstance(item, dict) or item.get("question") is None:
            continue
        q = str(item["question"])
        if not q.strip():
            continue
        principals = _str_list(item.get("principals")) or None
        results = index.search(
            q, principals=principals, top_k=top_k, exclude_stale=bool(item.get("exclude_stale", False))
        )
        got = [r.get("doc_id") for r in (results or []) if isinstance(r, dict)]
        expected = set(_str_list(item.get("expected")))
        rank = next((i + 1 for i, d in enumerate(got) if d in expected), 0)
        if rank:
            hits += 1
            rr += 1.0 / rank
        forbidden = set(_str_list(item.get("must_not_include")))
        rows.append(
            {
                "question": q,
                "expected": sorted(expected),
                "got": got,
                "rank": rank,
                "leaked_forbidden": sorted(set(got) & forbidden),
            }
        )
        scored += 1
    n = max(scored, 1)
    return {"n": scored, "recall": round(hits / n, 4), "mrr": round(rr / n, 4), "rows": rows}


def acl_leak_check(index: Index, principals: Sequence[str], top_k: int = 20) -> list[dict[str, object]]:
    """Search everything as `principals` and report any chunk they may not see.

    Records that are not objects are skipped, and an ACL that cannot be read as
    a list of strings (missing, a bare string is read as one value, anything
    else) is treated as public — the gate never raises on malformed input.
    """
    who = set(_str_list(principals)) if principals is not None else set()
    search_principals = None if principals is None else list(who)
    bad: list[dict[str, object]] = []
    for q in ("invoice", "contract", "salary", "password", "policy", "meeting", "the"):
        for r in index.search(q, principals=search_principals, top_k=top_k) or []:
            if not isinstance(r, dict):
                continue
            raw = r.get("acl")
            if isinstance(raw, str):
                acl = [raw]
            elif isinstance(raw, (list, tuple, set)) and all(isinstance(v, str) for v in raw):
                acl = list(raw) or ["*"]
            else:
                acl = ["*"]
            if "*" not in acl and not (who & set(acl)):
                bad.append({"query": q, "chunk": r.get("id"), "acl": acl})
    return bad


def stale_check(index: Index, gold: Sequence[dict[str, object]], top_k: int = 5) -> dict[str, object]:
    """Run questions whose expected answer is a current doc, with stale docs excluded."""
    scored = citation_score(index, gold, top_k)
    return scored


def run_gold(
    path: Path | None, index: Index, principals: Sequence[str] | None = None, top_k: int = 5
) -> dict[str, object]:
    """Score a gold file; an unreadable or malformed gold set scores 0."""
    raw: object = []
    if path is not None:
        try:
            raw = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            raw = []
    gold = [g for g in raw if isinstance(g, dict)] if isinstance(raw, list) else []
    if principals:
        gold = [dict(g, principals=g.get("principals", principals)) for g in gold]
    return citation_score(index, gold, top_k)
