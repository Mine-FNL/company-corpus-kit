"""Build a redacted, ACL-tagged, chunked corpus from a mail + documents tree."""

from __future__ import annotations

import fnmatch
import json
import re
from collections.abc import Sequence
from pathlib import Path

from .ingest import collect, doc_id, thread_assign
from .redact import Redactor

DEFAULT_ACL = ["*"]
DEFAULT_CHUNK = 1500
DEFAULT_OVERLAP = 200


def _as_str_list(value: object, where: str) -> list[str]:
    """Accept a bare string or a list of strings; anything else is a config error."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return list(value)
    raise ValueError(f"acl.json: {where} must be a string or a list of strings")


def load_acl(path: Path | None) -> dict[str, object]:
    if not path:
        return {"default": DEFAULT_ACL, "rules": [], "stale": []}
    cfg = json.loads(Path(path).read_text())
    if not isinstance(cfg, dict):
        raise ValueError("acl.json must be a JSON object")
    cfg.setdefault("default", DEFAULT_ACL)
    cfg.setdefault("rules", [])
    cfg.setdefault("stale", [])
    cfg["default"] = _as_str_list(cfg["default"], "default")
    cfg["stale"] = _as_str_list(cfg["stale"], "stale")
    rules = cfg["rules"]
    if not isinstance(rules, list):
        raise ValueError("acl.json: 'rules' must be a list")
    normalised: list[dict[str, object]] = []
    for i, rule in enumerate(rules):
        if not isinstance(rule, dict):
            raise ValueError(f"acl.json: rules[{i}] must be an object")
        glob = rule.get("glob", "")
        if not isinstance(glob, str):
            raise ValueError(f"acl.json: rules[{i}].glob must be a string")
        normalised.append({"glob": glob, "acl": _as_str_list(rule.get("acl", cfg["default"]), f"rules[{i}].acl")})
    cfg["rules"] = normalised
    return cfg


def acl_for(source: str, cfg: dict[str, object]) -> list[str]:
    for rule in cfg.get("rules", []):  # type: ignore[union-attr]
        glob = rule.get("glob", "")
        if fnmatch.fnmatch(source, glob) or fnmatch.fnmatch(Path(source).name, glob):
            return list(rule.get("acl", cfg["default"]))
    return list(cfg.get("default", DEFAULT_ACL))  # type: ignore[arg-type]


def is_stale(source: str, cfg: dict[str, object]) -> bool:
    return any(fnmatch.fnmatch(source, g) or fnmatch.fnmatch(Path(source).name, g) for g in cfg.get("stale", []))  # type: ignore[union-attr]


def chunk_text(text: str, max_chars: int = DEFAULT_CHUNK, overlap: int = DEFAULT_OVERLAP) -> list[str]:
    """Split on blank lines, pack paragraphs up to max_chars, keep a tail overlap."""
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not text:
        return []
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    cur: list[str] = []
    size = 0
    for p in paras:
        while len(p) > max_chars:  # hard-split a giant paragraph
            if cur:
                chunks.append("\n\n".join(cur))
                cur, size = [], 0
            chunks.append(p[:max_chars])
            p = p[max_chars - overlap :]
        if size + len(p) + 2 > max_chars and cur:
            chunks.append("\n\n".join(cur))
            tail = cur[-1][-overlap:] if overlap and cur else ""
            cur = ([tail] if tail else []) + [p]
            size = sum(len(c) for c in cur) + 2 * (len(cur) - 1)
        else:
            cur.append(p)
            size += len(p) + 2
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def _unique_id(did: str, seen: set[str]) -> str:
    """Keep document ids unique: two messages can carry the same Message-ID."""
    if did not in seen:
        seen.add(did)
        return did
    n = 2
    while f"{did}-{n}" in seen:
        n += 1
    did = f"{did}-{n}"
    seen.add(did)
    return did


def build(
    root: Path,
    out: Path,
    acl_cfg: dict[str, object] | None = None,
    redact: bool = True,
    names: Sequence[str] | None = None,
    max_chars: int = DEFAULT_CHUNK,
    overlap: int = DEFAULT_OVERLAP,
    mapping_path: Path | None = None,
) -> dict[str, object]:
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = acl_cfg or {"default": DEFAULT_ACL, "rules": [], "stale": []}
    records = collect(root)
    threads = thread_assign(records)
    redactor = Redactor(names) if redact else None

    corpus: list[dict[str, object]] = []
    chunks: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    for rec in records:
        if rec.get("kind") == "email":
            text = "\n".join(x for x in [rec.get("subject") or "", rec.get("body") or ""] if x)
            did = rec.get("message_id") or doc_id(text, rec.get("source", ""))
            did = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(did))[:64]
            did = _unique_id(did, seen_ids)
            source = str(rec.get("source", ""))
            doc = {
                "id": did,
                "kind": "email",
                "source": source,
                "date": rec.get("date", ""),
                "subject": rec.get("subject", ""),
                "participants": sorted(set(rec.get("from", []) + rec.get("to", []) + rec.get("cc", []))),
                "sender": (rec.get("from") or [""])[0],
                "thread_id": threads.get(str(rec.get("message_id") or ""), did),
                "text": text,
            }
        else:
            text = str(rec.get("text", ""))
            source = str(rec.get("source", ""))
            doc = {
                "id": _unique_id(doc_id(text, source), seen_ids),
                "kind": "doc",
                "source": source,
                "date": "",
                "subject": "",
                "participants": [],
                "thread_id": "",
                "text": text,
            }
        acl = acl_for(source, cfg)
        doc["acl"] = acl
        doc["status"] = "superseded" if is_stale(source, cfg) else "active"
        if redactor is not None:
            doc = redactor.redact_record(doc)
        corpus.append(doc)
        for i, ct in enumerate(chunk_text(str(doc["text"]), max_chars, overlap)):
            chunks.append(
                {
                    "id": f"{doc['id']}#{i}",
                    "doc_id": doc["id"],
                    "kind": doc["kind"],
                    "source": doc["source"],
                    "date": doc["date"],
                    "thread_id": doc["thread_id"],
                    "acl": doc["acl"],
                    "status": doc["status"],
                    "text": ct,
                }
            )

    with (out / "corpus.jsonl").open("w") as f:
        for doc in corpus:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    with (out / "chunks.jsonl").open("w") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    if redactor is not None:
        redactor.save_mapping(Path(mapping_path) if mapping_path else out.parent / "redaction-map.json")
        redactor.save_tokens(out / "redaction-tokens.json")

    report = {
        "documents": len(corpus),
        "emails": sum(1 for d in corpus if d["kind"] == "email"),
        "docs": sum(1 for d in corpus if d["kind"] == "doc"),
        "chunks": len(chunks),
        "redactions": len(redactor.mapping) if redactor else 0,
        "superseded": sum(1 for d in corpus if d["status"] == "superseded"),
        "acl_values": sorted({a for d in corpus for a in d["acl"]}),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report
