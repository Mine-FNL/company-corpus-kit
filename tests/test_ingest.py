"""Mail and document ingestion: containers, quote trimming, threading."""

import mailbox
from email import policy
from email.message import EmailMessage, Message
from email.parser import BytesParser

from corpuskit import ingest
from corpuskit.ingest import (
    _addr_pairs,
    _date_iso,
    _norm_subject,
    collect,
    doc_id,
    message_to_record,
    thread_assign,
    trim_quotes,
)


def _mail_bytes(
    msg_id="<x@corp>",
    sender="Alice <alice@corp.example>",
    to="Bob <bob@corp.example>",
    subject="Hello",
    date="Mon, 05 Jan 2026 09:00:00 +0000",
    body="hi",
    refs=None,
    html=False,
):
    m = EmailMessage()
    m["Message-ID"] = msg_id
    m["From"] = sender
    m["To"] = to
    m["Subject"] = subject
    m["Date"] = date
    if refs:
        m["References"] = " ".join(refs)
        m["In-Reply-To"] = refs[-1]
    if html:
        m.set_content("<p>html body</p>", subtype="html")
    else:
        m.set_content(body)
    return m.as_bytes()


def _maildir(root):
    for sub in ("cur", "new", "tmp"):
        (root / sub).mkdir(parents=True)
    return root


# --- quote / signature trimming -------------------------------------------


def test_trim_quotes_empty():
    assert trim_quotes("") == ""


def test_trim_quotes_cuts_the_on_wrote_line():
    body = "Answer here.\n\nOn Mon, 5 Jan 2026 at 09:00, Alice <a@x.com> wrote:\n> earlier\n"
    assert trim_quotes(body) == "Answer here."


def test_trim_quotes_cuts_a_forwarded_message_header():
    body = "FYI.\n\n---------- Forwarded message ---------\nFrom: x\n"
    assert trim_quotes(body) == "FYI."


def test_trim_quotes_cuts_an_outlook_header_block():
    body = "Agreed.\n\nFrom: Alice\nSent: Monday\nTo: Bob\nSubject: Re: x\n"
    assert trim_quotes(body) == "Agreed."


def test_trim_quotes_drops_quotes_signature_and_mobile_footer():
    body = "Body text.\n\n> quoted\n\n-- \nAlice\nSent from my iPhone\n"
    assert trim_quotes(body) == "Body text."


def test_trim_quotes_drops_get_outlook_footer():
    body = "Body text.\n\nGet Outlook for iOS\n"
    assert trim_quotes(body) == "Body text."


def test_trim_quotes_normalises_crlf_and_blank_runs():
    assert trim_quotes("one\r\n\r\n\r\n\r\ntwo\r\n") == "one\n\ntwo"


# --- small helpers --------------------------------------------------------


def test_norm_subject_strips_prefixes_and_lowercases():
    assert _norm_subject("Re: Fwd: RE: Hello There") == "hello there"
    assert _norm_subject("") == ""


def test_addr_pairs_lowercases_addresses():
    assert _addr_pairs("Alice <A@X.com>, b@y.com") == ["a@x.com", "b@y.com"]
    assert _addr_pairs("") == []


def test_date_iso_valid_and_invalid():
    assert _date_iso("Mon, 05 Jan 2026 09:00:00 +0000").startswith("2026-01-05")
    assert _date_iso("not a date") == ""


def test_doc_id_is_stable_and_text_sensitive():
    a = doc_id("hello", "docs/a.md")
    assert a == doc_id("hello", "docs/a.md")
    assert a != doc_id("hello!", "docs/a.md")
    assert len(a) == 16


# --- message -> record ----------------------------------------------------


def test_message_to_record_strips_html_body():
    msg = BytesParser(policy=policy.default).parsebytes(_mail_bytes(html=True))
    rec = message_to_record(msg)
    assert "html body" in rec["body"]
    assert "<p>" not in rec["body"]


def test_message_to_record_falls_back_to_raw_payload():
    msg = Message()  # compat32 message: no get_body()
    msg["Message-ID"] = "<m@corp>"
    msg["From"] = "a@x.com"
    msg.set_payload("plain payload body")
    rec = message_to_record(msg)
    assert rec["body"] == "plain payload body"


def test_message_to_record_survives_a_get_body_error():
    class Boom:
        def get(self, key, default=None):
            return default

        def get_body(self, **kwargs):
            raise RuntimeError("boom")

        def is_multipart(self):
            return False

        def get_payload(self, decode=True):
            return b""

    rec = message_to_record(Boom())
    assert rec["kind"] == "email"
    assert rec["body"] == ""


def test_parse_bytes_returns_none_on_a_parser_error(monkeypatch):
    class BoomParser:
        def __init__(self, *args, **kwargs):
            pass

        def parsebytes(self, data):
            raise ValueError("bad message")

    monkeypatch.setattr(ingest, "BytesParser", BoomParser)
    assert ingest._parse_bytes(b"whatever") is None


# --- containers -----------------------------------------------------------


def test_maildir_records_read_cur_and_new(tmp_path):
    md = _maildir(tmp_path / "maildir")
    (md / "cur" / "1.eml").write_bytes(_mail_bytes(msg_id="<a@corp>", body="first"))
    (md / "new" / "2.eml").write_bytes(_mail_bytes(msg_id="<b@corp>", body="second"))
    recs = list(ingest._maildir_records(md))
    assert {r["message_id"] for r in recs} == {"<a@corp>", "<b@corp>"}


def test_maildir_records_missing_container_returns_empty(tmp_path):
    assert list(ingest._maildir_records(tmp_path / "nope")) == []


def test_maildir_records_skips_an_unreadable_message(tmp_path, monkeypatch):
    md = _maildir(tmp_path / "maildir")
    (md / "cur" / "1.eml").write_bytes(_mail_bytes())

    def boom(self, key):
        raise OSError("unreadable")

    monkeypatch.setattr(mailbox.Maildir, "get_bytes", boom)
    assert list(ingest._maildir_records(md)) == []


def test_mbox_records_set_a_source(tmp_path):
    p = tmp_path / "archive.mbox"
    box = mailbox.mbox(str(p), create=True)
    box.add(_mail_bytes(msg_id="<m1@corp>", body="one"))
    box.add(_mail_bytes(msg_id="<m2@corp>", body="two"))
    box.flush()
    box.close()
    recs = list(ingest._mbox_records(p))
    assert len(recs) == 2
    assert recs[0]["source"].startswith("archive.mbox#")


def test_mbox_records_skips_an_unreadable_message(tmp_path, monkeypatch):
    p = tmp_path / "archive.mbox"
    box = mailbox.mbox(str(p), create=True)
    box.add(_mail_bytes(msg_id="<m@corp>", body="one"))
    box.flush()
    box.close()

    def boom(self, key):
        raise OSError("unreadable")

    monkeypatch.setattr(mailbox.mbox, "get_bytes", boom)
    assert list(ingest._mbox_records(p)) == []


def test_mbox_records_on_a_missing_file_returns_empty(tmp_path):
    assert list(ingest._mbox_records(tmp_path / "nope.mbox")) == []


# --- collect --------------------------------------------------------------


def test_collect_reads_maildir_loose_eml_and_documents(tmp_path):
    root = tmp_path / "company"
    md = _maildir(root / "mail" / "maildir")
    (md / "cur" / "1.eml").write_bytes(_mail_bytes(msg_id="<a@corp>", body="maildir body"))
    root.mkdir(exist_ok=True)
    (root / "loose.eml").write_bytes(_mail_bytes(msg_id="<b@corp>", body="loose body"))
    (root / "docs").mkdir()
    (root / "docs" / "note.md").write_text("# note\n\ntext")
    (root / "docs" / "empty.txt").write_text("   ")

    recs = collect(root)
    sources = {r["source"] for r in recs}
    assert "mail/maildir" in sources
    assert "loose.eml" in sources
    assert "docs/note.md" in sources
    assert "docs/empty.txt" not in sources  # blank text is skipped
    assert {r["kind"] for r in recs} == {"email", "doc"}


def test_collect_reads_mbox_by_suffix_and_by_name(tmp_path):
    root = tmp_path / "company"
    root.mkdir()
    p = root / "archive.mbox"
    box = mailbox.mbox(str(p), create=True)
    box.add(_mail_bytes(msg_id="<m@corp>", body="mbox body"))
    box.flush()
    box.close()
    (root / "inbox").write_bytes(p.read_bytes())

    recs = collect(root)
    assert len(recs) == 2
    assert all(r["kind"] == "email" for r in recs)


# --- threading ------------------------------------------------------------


def test_thread_assign_groups_referenced_messages():
    recs = [
        {"message_id": "<a@corp>", "references": []},
        {"message_id": "<b@corp>", "references": ["<a@corp>"]},
        {"message_id": "<c@corp>", "references": []},
        {"message_id": "", "references": ["<a@corp>"]},
    ]
    threads = thread_assign(recs)
    assert threads["<a@corp>"] == threads["<b@corp>"]
    assert threads["<c@corp>"] != threads["<a@corp>"]
    assert "" not in threads


def test_unparseable_date_header_does_not_abort_the_build(tmp_path):
    root = tmp_path / "company"
    (root / "mail").mkdir(parents=True)
    (root / "mail" / "bad-date.eml").write_bytes(
        b"Message-ID: <bad@corp>\r\nFrom: a@x.com\r\nTo: b@y.com\r\nSubject: hi\r\n"
        b"Date: not a date\r\nContent-Type: text/plain\r\n\r\nbody text\r\n"
    )
    recs = collect(root)
    assert len(recs) == 1
    assert recs[0]["date"] == ""
    assert recs[0]["subject"] == "hi"
    assert recs[0]["body"].strip() == "body text"


def test_unparseable_header_does_not_abort_the_build(tmp_path):
    root = tmp_path / "company"
    (root / "mail").mkdir(parents=True)
    (root / "mail" / "bad-from.eml").write_bytes(
        b"Message-ID: <bad2@corp>\r\nFrom: \r\nTo: b@y.com\r\nSubject: hi\r\n"
        b"Date: Mon, 05 Jan 2026 09:00:00 +0000\r\nContent-Type: text/plain\r\n\r\nbody\r\n"
    )
    recs = collect(root)
    assert len(recs) == 1
    assert recs[0]["from"] == []
