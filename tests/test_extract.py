"""Text extraction: office formats, plain text, HTML and PDF."""

import sys
import zipfile
from pathlib import Path

import pytest

from corpuskit.extract import extract_text

_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


def _write_docx(path: Path) -> Path:
    doc = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<w:document xmlns:w="{_W}"><w:body>'
        "<w:p><w:r><w:t>Hello </w:t></w:r><w:r><w:t>docx</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>Second paragraph</w:t></w:r></w:p>"
        "</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", doc)
    return path


def _write_xlsx(path: Path, shared: bool = True) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        if shared:
            z.writestr(
                "xl/sharedStrings.xml",
                f'<?xml version="1.0"?><sst xmlns="{_S}"><si><t>Alice</t></si><si><t>185000</t></si></sst>',
            )
        z.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0"?>'
            f'<worksheet xmlns="{_S}"><sheetData>'
            '<row r="1"><c t="s"><v>0</v></c><c t="s"><v>1</v></c></row>'
            '<row r="2"><c><v>42</v></c><c t="s"><v>9</v></c><c/></row>'
            "</sheetData></worksheet>",
        )
    return path


def _write_pdf(path: Path, text: str = "Hello PDF") -> Path:
    stream = b"BT /F1 24 Tf 20 100 Td (%s) Tj ET" % text.encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref_at = len(out)
    out += b"xref\n0 %d\n" % (len(objs) + 1)
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref_at)
    path.write_bytes(bytes(out))
    return path


def test_docx_paragraphs_are_joined(tmp_path):
    p = _write_docx(tmp_path / "note.docx")
    assert extract_text(p) == "Hello docx\nSecond paragraph"


def test_xlsx_resolves_shared_strings(tmp_path):
    p = _write_xlsx(tmp_path / "sheet.xlsx")
    out = extract_text(p)
    assert out.startswith("## xl/worksheets/sheet1.xml")
    assert "Alice\t185000" in out
    # out-of-range shared index stays raw; a cell with no <v> contributes ""
    assert "42\t9\t" in out


def test_xlsx_without_shared_strings_keeps_raw_indexes(tmp_path):
    p = _write_xlsx(tmp_path / "plain.xlsx", shared=False)
    out = extract_text(p)
    assert "0\t1" in out


def test_html_strips_scripts_styles_and_tags(tmp_path):
    p = tmp_path / "page.html"
    p.write_text(
        "<html><head><style>p{color:red}</style><script>var x = 1;</script></head>"
        "<body><p>Hello &amp; welcome</p></body></html>"
    )
    out = extract_text(p)
    assert "Hello & welcome" in out
    assert "var x" not in out
    assert "color:red" not in out


def test_htm_suffix_uses_the_html_path(tmp_path):
    p = tmp_path / "page.htm"
    p.write_text("<p>hi</p>")
    assert "hi" in extract_text(p)


@pytest.mark.parametrize("suffix", [".md", ".txt", ".csv", ".tsv", ".json", ".log", ".rst"])
def test_plain_text_suffixes(tmp_path, suffix):
    p = tmp_path / ("file" + suffix)
    p.write_text("plain content")
    assert extract_text(p) == "plain content"


def test_pdf_text_when_pypdf_is_available(tmp_path):
    pytest.importorskip("pypdf")
    p = _write_pdf(tmp_path / "doc.pdf")
    assert "Hello PDF" in extract_text(p)


def test_pdf_returns_empty_when_pypdf_is_missing(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pypdf", None)
    p = _write_pdf(tmp_path / "doc.pdf")
    assert extract_text(p) == ""


def test_unreadable_pdf_returns_empty(tmp_path):
    p = tmp_path / "broken.pdf"
    p.write_bytes(b"not a pdf at all")
    assert extract_text(p) == ""


def test_unknown_suffix_returns_empty(tmp_path):
    p = tmp_path / "file.bin"
    p.write_bytes(b"\x00\x01")
    assert extract_text(p) == ""


def test_broken_docx_returns_empty(tmp_path):
    p = tmp_path / "broken.docx"
    p.write_bytes(b"not a zip")
    assert extract_text(p) == ""


_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"


def _write_pptx(path: Path, slides: list[list[str]]) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for i, paras in enumerate(slides, start=1):
            body = "".join(f"<a:p><a:r><a:t>{para}</a:t></a:r></a:p>" for para in paras)
            xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                f'<p:sld xmlns:p="{_P_NS}" xmlns:a="{_A_NS}">'
                f"<p:cSld><p:spTree>{body}</p:spTree></p:cSld></p:sld>"
            )
            z.writestr(f"ppt/slides/slide{i}.xml", xml)
    return path


def test_pptx_groups_paragraphs_and_separates_slides(tmp_path):
    p = _write_pptx(tmp_path / "deck.pptx", [["Title", "", "First bullet"], ["Second slide"]])
    assert extract_text(p) == "Title\nFirst bullet\n\nSecond slide"


def test_pptx_slides_are_read_in_numeric_order(tmp_path):
    p = _write_pptx(tmp_path / "many.pptx", [[f"slide {i}"] for i in range(1, 11)])
    blocks = extract_text(p).split("\n\n")
    assert len(blocks) == 10
    assert blocks[0] == "slide 1"
    assert blocks[-1] == "slide 10"


def test_broken_pptx_returns_empty(tmp_path):
    p = tmp_path / "broken.pptx"
    p.write_bytes(b"not a zip")
    assert extract_text(p) == ""
