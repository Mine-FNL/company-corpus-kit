"""Gates, index ACL edges and pipeline helpers not covered elsewhere."""

import json

from corpuskit import pipeline
from corpuskit.eval import acl_leak_check, run_gold, stale_check
from corpuskit.index import Index


def _index(tmp_path, chunks):
    p = tmp_path / "chunks.jsonl"
    p.write_text("\n".join(json.dumps(c) for c in chunks) + "\n")
    return Index.load(p)


def test_search_without_principals_returns_every_chunk(tmp_path):
    idx = _index(
        tmp_path,
        [
            {"id": "a", "doc_id": "a", "text": "holiday policy", "acl": ["group:hr"], "status": "active"},
            {"id": "b", "doc_id": "b", "text": "holiday policy", "acl": ["*"], "status": "active"},
        ],
    )
    hits = idx.search("holiday policy", principals=None, top_k=10)
    assert {h["id"] for h in hits} == {"a", "b"}


def test_acl_leak_check_flags_a_chunk_the_principal_may_not_see():
    class LeakyIndex:
        def search(self, query, principals=None, top_k=20):
            return [{"id": "secret", "acl": ["group:hr"]}]

    leaks = acl_leak_check(LeakyIndex(), ["group:all"])
    assert leaks and leaks[0]["chunk"] == "secret"
    assert leaks[0]["acl"] == ["group:hr"]


def test_stale_check_scores_with_stale_documents_excluded(tmp_path):
    idx = _index(
        tmp_path,
        [
            {"id": "old", "doc_id": "old", "text": "holiday policy 20 days", "acl": ["*"], "status": "superseded"},
            {"id": "new", "doc_id": "new", "text": "holiday policy 25 days", "acl": ["*"], "status": "active"},
        ],
    )
    gold = [{"question": "holiday policy", "expected": ["new"], "exclude_stale": True}]
    out = stale_check(idx, gold, top_k=5)
    assert out["recall"] == 1.0
    assert out["rows"][0]["got"] == ["new"]


def test_run_gold_applies_default_principals(tmp_path):
    idx = _index(
        tmp_path,
        [
            {"id": "a", "doc_id": "a", "text": "holiday policy", "acl": ["group:hr"], "status": "active"},
        ],
    )
    gold_path = tmp_path / "gold.json"
    gold_path.write_text(json.dumps([{"question": "holiday policy", "expected": ["a"]}]))
    out = run_gold(gold_path, idx, principals=["group:hr"], top_k=5)
    assert out["recall"] == 1.0
    assert out["rows"][0]["rank"] == 1


def test_load_acl_without_a_path_returns_defaults():
    assert pipeline.load_acl(None) == {"default": ["*"], "rules": [], "stale": []}


def test_chunk_text_on_blank_input_returns_no_chunks():
    assert pipeline.chunk_text("   ") == []


def test_chunk_text_hard_splits_a_giant_paragraph():
    text = "short paragraph\n\n" + "y" * 250
    chunks = pipeline.chunk_text(text, max_chars=100, overlap=20)
    assert chunks[0] == "short paragraph"
    assert len(chunks) >= 3
    assert all(len(c) <= 100 for c in chunks)


def test_index_tolerates_non_string_chunk_text():
    idx = Index([{"id": "a", "doc_id": "a", "text": 12345, "acl": ["*"], "status": "active"}])
    assert [h["id"] for h in idx.search("12345")] == ["a"]
