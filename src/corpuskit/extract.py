"""Text extraction for office documents, with no third-party imports at core.

.docx / .xlsx / .pptx are zip+XML, so they are parsed with the standard library.
.pdf needs pypdf (optional extra); .html / .md / .txt / .csv are plain text.
"""

from __future__ import annotations

import html as _html
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


def _docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    paras = []
    for p in root.iter(_W + "p"):
        paras.append("".join(t.text or "" for t in p.iter(_W + "t")))
    return "\n".join(paras)


def _xlsx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.iter(_S + "si"):
                shared.append("".join(t.text or "" for t in si.iter(_S + "t")))
        out = []
        sheets = sorted(n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        for sheet in sheets:
            out.append("## " + sheet)
            root = ET.fromstring(z.read(sheet))
            for row in root.iter(_S + "row"):
                cells = []
                for c in row.iter(_S + "c"):
                    v = c.find(_S + "v")
                    val = v.text if v is not None and v.text else ""
                    if c.get("t") == "s" and val.isdigit() and int(val) < len(shared):
                        val = shared[int(val)]
                    cells.append(val)
                if cells:
                    out.append("\t".join(cells))
        return "\n".join(out)


def _slide_number(name: str) -> int:
    m = re.search(r"slide(\d+)\.xml$", name)
    return int(m.group(1)) if m else 0


def _pptx_text(path: Path) -> str:
    """Slide text: one line per <a:p> paragraph, slides separated by a blank line."""
    with zipfile.ZipFile(path) as z:
        slides = sorted(
            (n for n in z.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")),
            key=_slide_number,
        )
        blocks = []
        for name in slides:
            root = ET.fromstring(z.read(name))
            paras = []
            for p in root.iter(_A + "p"):
                text = "".join(t.text or "" for t in p.iter(_A + "t"))
                if text.strip():
                    paras.append(text)
            if paras:
                blocks.append("\n".join(paras))
    return "\n\n".join(blocks)


def _pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except Exception:  # optional dependency
        return ""
    try:
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception:
        return ""


_TAG = re.compile(r"<[^>]+>")


def _html_text(s: str) -> str:
    s = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", s)
    return _html.unescape(_TAG.sub(" ", s))


def extract_text(path: Path) -> str:
    """Return the plain text of `path`, or "" if it cannot be read."""
    path = Path(path)
    suffix = path.suffix.lower()
    try:
        if suffix == ".docx":
            return _docx_text(path)
        if suffix == ".xlsx":
            return _xlsx_text(path)
        if suffix == ".pptx":
            return _pptx_text(path)
        if suffix == ".pdf":
            return _pdf_text(path)
        if suffix in (".html", ".htm"):
            return _html_text(path.read_text(errors="ignore"))
        if suffix in (".md", ".txt", ".csv", ".tsv", ".json", ".log", ".rst"):
            return path.read_text(errors="ignore")
    except Exception:
        return ""
    return ""
