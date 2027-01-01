"""Deterministic redaction: all seven classes, stability and edge cases."""

import json
import os
import stat

from corpuskit.redact import KINDS, Redactor, _luhn_ok


def test_kinds_are_the_seven_documented_classes():
    assert KINDS == ("EMAIL", "PHONE", "CARD", "IBAN", "IPV4", "DOB", "PERSON")


def test_luhn_check_accepts_valid_and_rejects_invalid():
    assert _luhn_ok("4111111111111111") is True
    assert _luhn_ok("4111111111111112") is False
    assert _luhn_ok("4111-1111-1111-1111") is False  # non-digit input


def test_email_phone_iban_and_ipv4_are_redacted():
    r = Redactor()
    out = r.redact("mail carol@acme.example call +15125550143 iban DE89370400440532013000 host 10.0.0.7")
    assert "<<EMAIL_1>>" in out and "carol@acme.example" not in out
    assert "<<PHONE_1>>" in out and "+15125550143" not in out
    assert "<<IBAN_1>>" in out and "DE89370400440532013000" not in out
    assert "<<IPV4_1>>" in out and "10.0.0.7" not in out


def test_card_is_redacted_only_when_luhn_valid():
    good = Redactor()
    assert "<<CARD_1>>" in good.redact("card 4111111111111111")
    assert good.mapping["<<CARD_1>>"] == "4111111111111111"

    bad = Redactor()
    assert bad.redact("card 4111111111111112") == "card 4111111111111112"
    assert bad.mapping == {}


def test_card_with_doubled_digits_above_nine_is_accepted():
    r = Redactor()
    assert _luhn_ok("4012888888881881") is True
    assert "<<CARD_1>>" in r.redact("card 4012888888881881")


def test_dob_class_fires_when_the_phone_pattern_cannot_match():
    r = Redactor()
    out = r.redact("v.1990-01-31")
    assert "<<DOB_1>>" in out
    assert r.mapping["<<DOB_1>>"] == "1990-01-31"


def test_person_class_uses_supplied_names():
    r = Redactor(["Alice Smith", "Bob"])
    out = r.redact("Alice Smith and Bob and Alice Smith")
    assert out.count("<<PERSON_1>>") == 2
    assert "<<PERSON_2>>" in out


def test_short_numbers_are_left_alone():
    r = Redactor()
    text = "order 12345 and code 555-0100"
    assert r.redact(text) == text
    assert r.mapping == {}


def test_tokens_are_stable_and_redaction_is_idempotent():
    r = Redactor()
    once = r.redact("carol@acme.example and carol@acme.example")
    assert once.count("<<EMAIL_1>>") == 2
    assert r.redact(once) == once
    assert list(r.mapping) == ["<<EMAIL_1>>"]


def test_empty_text_passes_through():
    assert Redactor().redact("") == ""


def test_redact_record_covers_strings_and_lists_without_mutating_input():
    r = Redactor(["Alice Smith"])
    rec = {
        "text": "mail carol@acme.example",
        "subject": "hi",
        "body": "b",
        "from": ["Alice Smith <a@x.com>"],
        "to": ["b@y.com"],
        "cc": [],
        "participants": ["Alice Smith"],
        "sender": "Alice Smith <a@x.com>",
        "other": 5,
    }
    out = r.redact_record(rec)
    assert out["text"] == "mail <<EMAIL_1>>"
    assert out["subject"] == "hi"
    assert out["to"] == ["<<EMAIL_3>>"]
    assert out["participants"] == ["<<PERSON_1>>"]
    assert "<<PERSON_1>>" in out["sender"]
    assert out["other"] == 5
    assert rec["text"] == "mail carol@acme.example"


def test_save_mapping_writes_owner_only_json(tmp_path):
    r = Redactor()
    r.redact("mail carol@acme.example")
    p = tmp_path / "nested" / "redaction-map.json"
    r.save_mapping(p)
    assert json.loads(p.read_text()) == {"<<EMAIL_1>>": "carol@acme.example"}
    assert stat.S_IMODE(p.stat().st_mode) == 0o600


def test_save_mapping_survives_a_chmod_failure(tmp_path, monkeypatch):
    r = Redactor()
    r.redact("mail carol@acme.example")

    def boom(path, mode):
        raise OSError("chmod not permitted")

    monkeypatch.setattr(os, "chmod", boom)
    p = tmp_path / "map.json"
    r.save_mapping(p)  # must not raise
    assert json.loads(p.read_text()) == {"<<EMAIL_1>>": "carol@acme.example"}


def test_save_tokens_lists_tokens_without_originals(tmp_path):
    r = Redactor()
    r.redact("mail carol@acme.example and +15125550143")
    p = tmp_path / "redaction-tokens.json"
    r.save_tokens(p)
    body = p.read_text()
    assert json.loads(body) == sorted(r.mapping)
    assert all(t.startswith("<<") for t in json.loads(body))
    assert "carol@acme.example" not in body


def test_redact_record_leaves_non_string_list_values_alone():
    r = Redactor()
    out = r.redact_record({"participants": ["Alice Smith", 123, None]})
    assert out["participants"] == ["Alice Smith", 123, None]
