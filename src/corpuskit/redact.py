"""Deterministic PII redaction with a reversible, local-only mapping.

Every hit becomes a stable token such as <<EMAIL_1>>.  The mapping token ->
original value is written to a separate file that never goes into the corpus
directory.  Redaction is idempotent: re-running on already-redacted text is a
no-op.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

TOKEN = r"<<%s_%d>>"

RE_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
RE_IBAN = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")
RE_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
RE_PHONE = re.compile(r"(?<![\w.])(?:\+|00)?\d[\d\s().\-]{7,}\d(?![\w])")
RE_CARD = re.compile(r"(?<![\d])(?:\d[ \-]?){13,19}(?![\d])")
RE_DOB = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")

KINDS = ("EMAIL", "PHONE", "CARD", "IBAN", "IPV4", "DOB", "PERSON")


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        if not ch.isdigit():
            return False
        n = int(ch)
        if alt:
            n *= 2
            if n > 9:
                n -= 9
        total += n
        alt = not alt
    return total % 10 == 0


class Redactor:
    """Replace PII with tokens, remembering the original values in a mapping."""

    def __init__(self, names: Optional[List[str]] = None):
        self.mapping: Dict[str, str] = {}
        self._reverse: Dict[str, str] = {}
        self._names = [n for n in (names or []) if n.strip()]
        self._name_re = (
            re.compile("|".join(re.escape(n) for n in sorted(set(self._names), key=len, reverse=True)))
            if self._names
            else None
        )

    def _token(self, kind: str, value: str) -> str:
        if value in self._reverse:
            return self._reverse[value]
        n = sum(1 for t in self.mapping if t.startswith("<<%s_" % kind)) + 1
        tok = TOKEN % (kind, n)
        self.mapping[tok] = value
        self._reverse[value] = tok
        return tok

    def redact(self, text: str) -> str:
        if not text:
            return text
        for m in list(RE_EMAIL.finditer(text)):
            text = text.replace(m.group(0), self._token("EMAIL", m.group(0)))
        for m in list(RE_IBAN.finditer(text)):
            text = text.replace(m.group(0), self._token("IBAN", m.group(0)))
        for m in list(RE_IPV4.finditer(text)):
            text = text.replace(m.group(0), self._token("IPV4", m.group(0)))
        for m in list(RE_CARD.finditer(text)):
            digits = re.sub(r"\D", "", m.group(0))
            if 13 <= len(digits) <= 19 and _luhn_ok(digits):
                text = text.replace(m.group(0), self._token("CARD", m.group(0)))
        for m in list(RE_PHONE.finditer(text)):
            digits = re.sub(r"\D", "", m.group(0))
            if 8 <= len(digits) <= 15:
                text = text.replace(m.group(0), self._token("PHONE", m.group(0)))
        for m in list(RE_DOB.finditer(text)):
            text = text.replace(m.group(0), self._token("DOB", m.group(0)))
        if self._name_re is not None:
            for m in list(self._name_re.finditer(text)):
                text = text.replace(m.group(0), self._token("PERSON", m.group(0)))
        return text

    def redact_record(self, rec: Dict[str, object]) -> Dict[str, object]:
        out = dict(rec)
        for key in ("text", "subject", "body"):
            if isinstance(out.get(key), str):
                out[key] = self.redact(out[key])  # type: ignore[arg-type]
        for key in ("from", "to", "cc", "participants"):
            if isinstance(out.get(key), list):
                out[key] = [self.redact(v) for v in out[key]]  # type: ignore[index]
        if isinstance(out.get("sender"), str):
            out["sender"] = self.redact(out["sender"])  # type: ignore[arg-type]
        return out

    def save_mapping(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.mapping, indent=1, ensure_ascii=False))
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

    def save_tokens(self, path: Path) -> None:
        """Write the set of tokens (no originals) so eval can spot leaks."""
        Path(path).write_text(json.dumps(sorted(self.mapping), indent=1))
