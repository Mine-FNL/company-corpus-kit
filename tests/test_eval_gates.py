"""Gates, index ACL edges and pipeline helpers not covered elsewhere."""

import json

from corpuskit import pipeline
from corpuskit.eval import acl_leak_check, citation_score, run_gold, stale_check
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


def test_citation_score_skips_malformed_gold_items():
    idx = Index([{"id": "a", "doc_id": "a", "text": "holiday policy", "acl": ["*"], "status": "active"}])
    gold = [{"expected": ["a"]}, "not-an-object", None, {"question": None}, {"question": "   "}]
    assert citation_score(idx, gold) == {"n": 0, "recall": 0.0, "mrr": 0.0, "rows": []}


def test_citation_score_with_empty_or_none_gold():
    empty = {"n": 0, "recall": 0.0, "mrr": 0.0, "rows": []}
    assert citation_score(Index([]), []) == empty
    assert citation_score(Index([]), None) == empty


def test_citation_score_normalises_non_list_fields():
    idx = Index([{"id": "a", "doc_id": "a", "text": "holiday policy", "acl": ["*"], "status": "active"}])
    out = citation_score(
        idx,
        [{"question": "holiday policy", "expected": ["a", 5], "principals": "group:hr", "must_not_include": "b"}],
    )
    assert out["n"] == 1
    row = out["rows"][0]
    assert row["expected"] == ["a"]
    assert row["rank"] == 1
    assert row["leaked_forbidden"] == []


def test_citation_score_ignores_unusable_field_types():
    idx = Index([{"id": "a", "doc_id": "a", "text": "holiday policy", "acl": ["*"], "status": "active"}])
    out = citation_score(idx, [{"question": "holiday policy", "expected": 5, "principals": {"a": 1}}])
    assert out["n"] == 1
    assert out["rows"][0]["expected"] == []
    assert out["rows"][0]["rank"] == 0


def test_run_gold_tolerates_malformed_gold(tmp_path):
    idx = Index([{"id": "a", "doc_id": "a", "text": "holiday policy", "acl": ["*"], "status": "active"}])
    empty = {"n": 0, "recall": 0.0, "mrr": 0.0, "rows": []}
    for content in ("null", "{}", '"a string"', "[1, 2]", '[{"expected": ["a"]}]', "not json at all"):
        p = tmp_path / "gold.json"
        p.write_text(content)
        assert run_gold(p, idx) == empty
    assert run_gold(None, idx) == empty
    assert run_gold(tmp_path / "missing.json", idx) == empty


def test_acl_leak_check_tolerates_bad_records():
    class WeirdIndex:
        def search(self, query, principals=None, top_k=20):
            return [
                None,
                "not-a-record",
                {"id": "x"},
                {"id": "y", "acl": "group:hr"},
                {"id": "z", "acl": 5},
                {"id": "w", "acl": ["group:hr", 5]},
            ]

    leaks = acl_leak_check(WeirdIndex(), ["group:all"])
    assert {leak["chunk"] for leak in leaks} == {"y"}
    assert all(leak["acl"] == ["group:hr"] for leak in leaks)


def test_acl_leak_check_with_no_records_returns_empty():
    class EmptyIndex:
        def search(self, query, principals=None, top_k=20):
            return None

    assert acl_leak_check(EmptyIndex(), ["group:all"]) == []


def test_acl_leak_check_without_principals_does_not_crash():
    idx = Index([{"id": "a", "doc_id": "a", "text": "salary", "acl": ["group:hr"], "status": "active"}])
    leaks = acl_leak_check(idx, None)
    assert leaks and {leak["chunk"] for leak in leaks} == {"a"}
