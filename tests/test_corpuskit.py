import json

import pytest

from corpuskit import pipeline
from corpuskit.eval import acl_leak_check, citation_score, leakage_check
from corpuskit.index import Index
from corpuskit.ingest import trim_quotes
from corpuskit.style import reply_pairs


def _load(path):
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _build(tree, tmp_path):
    cfg = pipeline.load_acl(tree / "acl.json")
    out = tmp_path / "out"
    report = pipeline.build(tree, out, acl_cfg=cfg, mapping_path=tmp_path / "map.json")
    return out, report


def test_trim_quotes_drops_history_and_signature():
    body = "Hello there.\n\n> quoted line\n> another\n\n-- \nAlice\nsent from my iPhone\n"
    assert trim_quotes(body).strip() == "Hello there."


def test_trim_quotes_cuts_outlook_header():
    body = "Yes, agreed.\n\n-----Original Message-----\nFrom: x\nSent: y\nTo: z\n"
    assert trim_quotes(body).strip() == "Yes, agreed."


def test_build_counts_and_redaction(corpus_tree, tmp_path):
    out, report = _build(corpus_tree, tmp_path)
    assert report["emails"] == 2
    assert report["docs"] == 4
    assert report["redactions"] > 0
    assert report["superseded"] == 1
    text = (out / "corpus.jsonl").read_text()
    assert "@corp.example" not in text
    assert "carol@acme.example" not in text
    assert "<<EMAIL_1>>" in text
    # both emails landed in the same thread
    emails = [d for d in _load(out / "corpus.jsonl") if d["kind"] == "email"]
    assert emails[0]["thread_id"] == emails[1]["thread_id"]


def test_acl_blocks_hr_from_general_principal(corpus_tree, tmp_path):
    out, _ = _build(corpus_tree, tmp_path)
    idx = Index.load(out / "chunks.jsonl")
    all_hits = idx.search("salary", principals=["group:all"], top_k=10)
    assert not any("salaries" in h["source"] for h in all_hits)
    hr_hits = idx.search("salary", principals=["group:hr"], top_k=10)
    assert any("salaries" in h["source"] for h in hr_hits)
    assert acl_leak_check(idx, ["group:all"]) == []


def test_stale_document_excluded(corpus_tree, tmp_path):
    out, _ = _build(corpus_tree, tmp_path)
    idx = Index.load(out / "chunks.jsonl")
    got = idx.search("holiday policy paid leave", principals=["group:hr"], top_k=5, exclude_stale=True)
    assert got and all(h["status"] == "active" for h in got)
    assert not any("2023" in h["source"] for h in got)


def test_citation_gold_set(corpus_tree, tmp_path):
    out, _ = _build(corpus_tree, tmp_path)
    idx = Index.load(out / "chunks.jsonl")
    gold = [
        {
            "question": "how many holiday days does the policy allow",
            "expected": ["docs/hr/handbook.md"],
            "principals": ["group:hr"],
            "exclude_stale": True,
        },
        {
            "question": "when does the staging cluster restart",
            "expected": ["docs/eng/deploy.md"],
            "principals": ["group:all"],
        },
    ]
    # expected ids are doc ids, not sources, so look them up
    docs = {d["source"]: d["id"] for d in _load(out / "corpus.jsonl")}
    for g in gold:
        g["expected"] = [docs[g["expected"][0]]]
    score = citation_score(idx, gold, top_k=5)
    assert score["recall"] == 1.0


def test_leakage_check_flags_original_values():
    mapping = {"<<EMAIL_1>>": "carol@acme.example", "<<PHONE_1>>": "+15125550143"}
    assert leakage_check(["call carol@acme.example"], mapping)
    assert leakage_check(["call <<EMAIL_1>>"], mapping) == []


def test_style_pairs_from_thread(corpus_tree, tmp_path):
    out, _ = _build(corpus_tree, tmp_path)
    pairs = reply_pairs(_load(out / "corpus.jsonl"), min_chars=20)
    assert len(pairs) == 1
    assert "reply" in pairs[0]["prompt"].lower()
    assert "Acme" in pairs[0]["completion"]


def test_chunking_splits_long_text():
    text = "\n\n".join(f"paragraph {i} " + "x" * 400 for i in range(10))
    chunks = pipeline.chunk_text(text, max_chars=1000, overlap=100)
    assert len(chunks) > 1
    assert all(len(c) <= 1200 for c in chunks)


def test_duplicate_message_ids_get_distinct_doc_ids(tmp_path):
    root = tmp_path / "company"
    (root / "mail").mkdir(parents=True)
    for i, body in enumerate(("first copy", "second copy", "third copy")):
        (root / "mail" / f"m{i}.eml").write_bytes(
            (
                f"Message-ID: <dup@corp>\r\nFrom: a@x.com\r\nTo: b@y.com\r\nSubject: s{i}\r\n"
                f"Date: Mon, 05 Jan 2026 09:0{i}:00 +0000\r\nContent-Type: text/plain\r\n\r\n{body}\r\n"
            ).encode()
        )
    out = tmp_path / "out"
    report = pipeline.build(root, out, mapping_path=tmp_path / "map.json")
    corpus = _load(out / "corpus.jsonl")
    chunks = _load(out / "chunks.jsonl")
    assert report["emails"] == 3
    assert len({c["id"] for c in corpus}) == 3
    assert len({c["id"] for c in chunks}) == len(chunks)


def test_load_acl_normalises_bare_strings(tmp_path):
    p = tmp_path / "acl.json"
    p.write_text(
        json.dumps(
            {
                "default": "group:all",
                "rules": [{"glob": "docs/**", "acl": "group:hr"}],
                "stale": "docs/old.md",
            }
        )
    )
    cfg = pipeline.load_acl(p)
    assert cfg["default"] == ["group:all"]
    assert cfg["stale"] == ["docs/old.md"]
    assert cfg["rules"][0]["acl"] == ["group:hr"]
    assert pipeline.acl_for("docs/a.md", cfg) == ["group:hr"]


def test_load_acl_rejects_rules_that_are_not_a_list(tmp_path):
    p = tmp_path / "acl.json"
    p.write_text(json.dumps({"rules": "nope"}))
    with pytest.raises(ValueError):
        pipeline.load_acl(p)


def test_load_acl_rejects_a_non_object(tmp_path):
    p = tmp_path / "acl.json"
    p.write_text(json.dumps(["nope"]))
    with pytest.raises(ValueError):
        pipeline.load_acl(p)


def test_load_acl_rejects_a_non_string_acl(tmp_path):
    p = tmp_path / "acl.json"
    p.write_text(json.dumps({"rules": [{"glob": "docs/**", "acl": [1, 2]}]}))
    with pytest.raises(ValueError):
        pipeline.load_acl(p)
