"""Reply pairs for the style LoRA, and the train/valid writer."""

import json

from corpuskit.style import lora_command, reply_pairs, write_pairs


def _email(thread, sender, date, text, subject=""):
    return {"kind": "email", "thread_id": thread, "sender": sender, "date": date, "subject": subject, "text": text}


def test_reply_pairs_requires_a_different_person():
    corpus = [
        _email("t1", "a@x.com", "2026-01-01T09:00", "A body " + "x" * 100),
        _email("t1", "b@x.com", "2026-01-01T10:00", "B body " + "y" * 100),
    ]
    pairs = reply_pairs(corpus, min_chars=20)
    assert len(pairs) == 1
    assert pairs[0]["prompt"].startswith("Write the reply to this email.\n\n")
    assert pairs[0]["completion"].startswith("B body")


def test_reply_pairs_skips_the_same_sender():
    corpus = [
        _email("t1", "a@x.com", "2026-01-01T09:00", "A body " + "x" * 100),
        _email("t1", "a@x.com", "2026-01-01T10:00", "B body " + "y" * 100),
    ]
    assert reply_pairs(corpus, min_chars=20) == []


def test_reply_pairs_skips_short_bodies():
    corpus = [
        _email("t1", "a@x.com", "2026-01-01T09:00", "too short"),
        _email("t1", "b@x.com", "2026-01-01T10:00", "also short"),
    ]
    assert reply_pairs(corpus, min_chars=80) == []


def test_reply_pairs_skips_documents_and_unthreaded_mail():
    corpus = [
        {"kind": "doc", "thread_id": "t1", "text": "x" * 200},
        _email("", "a@x.com", "2026-01-01T09:00", "A " + "x" * 100),
        _email("", "b@x.com", "2026-01-01T10:00", "B " + "y" * 100),
    ]
    assert reply_pairs(corpus, min_chars=20) == []


def test_reply_pairs_falls_back_to_participants_and_truncates_the_prompt():
    corpus = [
        {
            "kind": "email",
            "thread_id": "t1",
            "participants": ["a@x.com"],
            "date": "2026-01-01T09:00",
            "text": "A" * 500,
        },
        {
            "kind": "email",
            "thread_id": "t1",
            "participants": ["b@x.com"],
            "date": "2026-01-01T10:00",
            "text": "B" * 200,
        },
    ]
    pairs = reply_pairs(corpus, min_chars=20, max_prompt_chars=50)
    assert len(pairs) == 1
    body = pairs[0]["prompt"].split("Write the reply to this email.\n\n", 1)[1]
    assert len(body) == 50


def test_reply_pairs_body_drops_a_repeated_subject_line():
    corpus = [
        _email("t1", "a@x.com", "2026-01-01T09:00", "Subject line\nA body " + "x" * 100, subject="Subject line"),
        _email("t1", "b@x.com", "2026-01-01T10:00", "B body " + "y" * 100),
    ]
    pairs = reply_pairs(corpus, min_chars=20)
    assert len(pairs) == 1
    body = pairs[0]["prompt"].split("Write the reply to this email.\n\n", 1)[1]
    assert "Subject line" not in body
    assert body.startswith("A body")


def test_write_pairs_small_set_has_no_validation_split(tmp_path):
    pairs = [{"prompt": f"p{i}", "completion": f"c{i}"} for i in range(3)]
    counts = write_pairs(pairs, tmp_path / "style-data")
    assert counts == {"train": 3, "valid": 0}
    rows = [json.loads(ln) for ln in (tmp_path / "style-data" / "train.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert (tmp_path / "style-data" / "valid.jsonl").read_text() == ""


def test_write_pairs_large_set_splits_validation(tmp_path):
    pairs = [{"prompt": f"p{i}", "completion": f"c{i}"} for i in range(20)]
    counts = write_pairs(pairs, tmp_path / "style-data", valid_frac=0.1)
    assert counts == {"train": 18, "valid": 2}
    train = [json.loads(ln) for ln in (tmp_path / "style-data" / "train.jsonl").read_text().splitlines()]
    valid = [json.loads(ln) for ln in (tmp_path / "style-data" / "valid.jsonl").read_text().splitlines()]
    assert len(train) == 18 and len(valid) == 2
    assert {r["prompt"] for r in train} | {r["prompt"] for r in valid} == {p["prompt"] for p in pairs}


def test_write_pairs_is_seeded(tmp_path):
    pairs = [{"prompt": f"p{i}", "completion": f"c{i}"} for i in range(20)]
    write_pairs(pairs, tmp_path / "a")
    write_pairs(pairs, tmp_path / "b")
    assert (tmp_path / "a" / "train.jsonl").read_text() == (tmp_path / "b" / "train.jsonl").read_text()


def test_lora_command_contains_model_data_and_iters():
    cmd = lora_command("mlx-community/Qwen2.5-7B-Instruct-4bit", "style-data", 300)
    assert cmd.startswith("mlx_lm lora --model mlx-community/Qwen2.5-7B-Instruct-4bit --train --data style-data")
    assert "--iters 300" in cmd
    assert "--adapter-path adapters" in cmd
