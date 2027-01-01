"""Load an email archive and a document tree into flat, redaction-ready records."""

from __future__ import annotations

import hashlib
import mailbox
import re
from collections.abc import Iterable
from email import policy
from email.parser import BytesParser
from email.utils import getaddresses, parsedate_to_datetime
from pathlib import Path

from .extract import extract_text

DOC_SUFFIXES = {".md", ".txt", ".docx", ".pdf", ".xlsx", ".pptx", ".html", ".htm", ".csv", ".tsv", ".rst", ".log"}

_CUT_RE = [
    re.compile(r"(?im)^-{2,}\s*Original Message\s*-{2,}\s*$"),
    re.compile(r"(?im)^-{2,}\s*Forwarded message\s*-{2,}\s*$"),
    re.compile(r"(?im)^On .{0,200}wrote:\s*$"),
    re.compile(r"(?im)^From:.{0,200}\nSent:.{0,200}\n(To:|Cc:|Subject:|$)", re.M),
]
_SIG_RE = re.compile(r"(?m)^--\s*$")
_PHONE_SIG_RE = re.compile(r"(?im)^(Sent from my (iPhone|iPad|Android).*|Get Outlook for .*)$")
_QUOTE_LINE = re.compile(r"^\s*>")


def trim_quotes(text: str) -> str:
    """Drop quoted history, signatures and mobile footers from a mail body."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for rx in _CUT_RE:
        m = rx.search(text)
        if m:
            text = text[: m.start()]
    lines = [ln for ln in text.split("\n") if not _QUOTE_LINE.match(ln)]
    text = "\n".join(lines)
    m = _SIG_RE.search(text)
    if m:
        text = text[: m.start()]
    text = _PHONE_SIG_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _norm_subject(subject: str) -> str:
    s = subject or ""
    while True:
        new = re.sub(r"^\s*(re|fwd|fw|aw|sv)\s*:\s*", "", s, flags=re.I)
        if new == s:
            break
        s = new
    return s.strip().lower()


def _addr_pairs(value: str) -> list[str]:
    return [addr.lower() for _, addr in getaddresses([value or ""]) if addr]


def _date_iso(value: str) -> str:
    try:
        return parsedate_to_datetime(value).isoformat()
    except Exception:
        return ""


def _header(msg: object, name: str) -> str:
    """Header value as a plain string.

    ``policy.default`` parses headers on access, and a malformed ``Date`` (or a
    similarly unparseable header) raises there — one bad message must not abort
    the whole build.
    """
    try:
        value = msg.get(name)  # type: ignore[attr-defined]
    except Exception:
        return ""
    return value or ""


def message_to_record(msg: object) -> dict[str, object]:
    """Convert an email.message.Message into a flat dict."""
    msg_id = _header(msg, "Message-ID").strip()
    refs = _header(msg, "References").split()
    in_reply_to = _header(msg, "In-Reply-To").strip()
    if in_reply_to:
        refs.append(in_reply_to)
    body = ""
    try:
        part = msg.get_body(preferencelist=("plain", "html")) if hasattr(msg, "get_body") else None
        if part is not None:
            body = part.get_content()
            if part.get_content_type() == "text/html":
                body = re.sub(r"<[^>]+>", " ", body)
    except Exception:
        body = ""
    if not body:
        payload = msg.get_payload(decode=True) if not msg.is_multipart() else b""
        if payload:
            body = payload.decode(errors="ignore")
    return {
        "kind": "email",
        "message_id": msg_id,
        "references": [r.strip() for r in refs if r.strip()],
        "from": _addr_pairs(_header(msg, "From"))[:1],
        "to": _addr_pairs(_header(msg, "To")),
        "cc": _addr_pairs(_header(msg, "Cc")),
        "subject": _header(msg, "Subject").strip(),
        "date": _date_iso(_header(msg, "Date")),
        "body": trim_quotes(body),
    }


def _parse_bytes(data: bytes) -> dict[str, object] | None:
    try:
        msg = BytesParser(policy=policy.default).parsebytes(data)
    except Exception:
        return None
    return message_to_record(msg)


def _maildir_records(root: Path) -> Iterable[dict[str, object]]:
    try:
        box = mailbox.Maildir(str(root), factory=None, create=False)
    except Exception:
        return []
    out = []
    for key in box.iterkeys():
        try:
            raw = box.get_bytes(key)
        except Exception:
            continue
        rec = _parse_bytes(raw)
        if rec:
            out.append(rec)
    return out


def _mbox_records(path: Path) -> Iterable[dict[str, object]]:
    out = []
    try:
        box = mailbox.mbox(str(path), create=False)
        for i, key in enumerate(box.iterkeys()):
            try:
                rec = _parse_bytes(box.get_bytes(key))
            except Exception:
                rec = None
            if rec:
                rec["source"] = f"{path.name}#{i}"
                out.append(rec)
    except Exception:
        pass
    return out


def collect(root: Path) -> list[dict[str, object]]:
    """Walk `root`; return records for emails and documents.

    Maildir/mbox containers are read through the mailbox module; loose .eml
    files and documents are read from the filesystem.
    """
    root = Path(root)
    records: list[dict[str, object]] = []
    maildirs = [p for p in root.rglob("*") if p.is_dir() and (p / "cur").is_dir() and (p / "new").is_dir()]

    def inside_maildir(p: Path) -> bool:
        return any(str(p).startswith(str(md) + "/") for md in maildirs)

    for md in maildirs:
        for rec in _maildir_records(md):
            rec["source"] = str(md.relative_to(root))
            records.append(rec)

    for p in sorted(root.rglob("*")):
        if p.is_dir() or inside_maildir(p):
            continue
        rel = str(p.relative_to(root))
        suffix = p.suffix.lower()
        if suffix == ".eml":
            rec = _parse_bytes(p.read_bytes())
            if rec:
                rec["source"] = rel
                records.append(rec)
        elif suffix in DOC_SUFFIXES:
            text = extract_text(p)
            if text.strip():
                records.append({"kind": "doc", "source": rel, "text": text})
        elif suffix in (".mbox",) or p.name.lower() in ("inbox", "sent", "all mail"):
            for rec in _mbox_records(p):
                rec.setdefault("source", rel)
                records.append(rec)
    return records


def thread_assign(records: list[dict[str, object]]) -> dict[str, str]:
    """Union-find over Message-ID / In-Reply-To / References; returns id -> thread id."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for rec in records:
        mid = rec.get("message_id") or ""
        if not mid:
            continue
        find(mid)
        for ref in rec.get("references") or []:
            union(ref, mid)

    threads: dict[str, str] = {}
    for mid in list(parent):
        threads[mid] = find(mid)
    return threads


def doc_id(text: str, source: str) -> str:
    h = hashlib.sha1()
    h.update(source.encode())
    h.update(b"\x00")
    h.update(text[:4096].encode(errors="ignore"))
    return h.hexdigest()[:16]
