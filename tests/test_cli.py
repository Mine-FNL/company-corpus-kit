"""CLI surface: every subcommand's success path plus one error path."""

import json
import runpy
import subprocess
import sys

import pytest

from corpuskit.cli import main


def _build(tree, tmp_path, out, extra=()):
    return main(
        [
            "build",
            str(tree),
            "-o",
            str(out),
            "--acl",
            str(tree / "acl.json"),
            "--mapping",
            str(tmp_path / "map.json"),
            *extra,
        ]
    )


# --- success paths --------------------------------------------------------


def test_build_writes_corpus_report_and_mapping(corpus_tree, tmp_path, capsys):
    out = tmp_path / "out"
    names = tmp_path / "names.txt"
    names.write_text("Alice Smith\nBob Jones\n")

    rc = main(
        [
            "build",
            str(corpus_tree),
            "-o",
            str(out),
            "--acl",
            str(corpus_tree / "acl.json"),
            "--names",
            str(names),
            "--mapping",
            str(tmp_path / "map.json"),
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["emails"] == 2
    assert (out / "corpus.jsonl").exists()
    assert (out / "chunks.jsonl").exists()
    assert (out / "redaction-tokens.json").exists()
    assert (tmp_path / "map.json").exists()
    assert "Alice Smith" not in (out / "corpus.jsonl").read_text()


def test_build_without_redaction_and_with_custom_chunking(corpus_tree, tmp_path, capsys):
    out = tmp_path / "out2"
    rc = main(["build", str(corpus_tree), "-o", str(out), "--no-redact", "--chunk", "200", "--overlap", "20"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["redactions"] == 0
    assert "alice.smith@corp.example" in (out / "corpus.jsonl").read_text()
    assert not (tmp_path / "redaction-map.json").exists()


def test_search_prints_scored_hits_and_honours_stale_exclusion(corpus_tree, tmp_path, capsys):
    out = tmp_path / "out"
    _build(corpus_tree, tmp_path, out)
    capsys.readouterr()

    rc = main(["search", str(out), "holiday policy", "--as", "group:hr", "-k", "5", "--exclude-stale"])
    assert rc == 0
    printed = capsys.readouterr().out
    assert "holiday policy" in printed
    assert "25 days" in printed
    assert "20 days" not in printed


def test_eval_prints_citation_scores_and_acl_leaks(corpus_tree, tmp_path, capsys):
    out = tmp_path / "out"
    _build(corpus_tree, tmp_path, out)
    capsys.readouterr()

    docs = {}
    for line in (out / "corpus.jsonl").read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            docs[rec["source"]] = rec["id"]
    gold = tmp_path / "gold.json"
    gold.write_text(
        json.dumps(
            [
                {
                    "question": "how many holiday days does the policy allow",
                    "expected": [docs["docs/hr/handbook.md"]],
                    "principals": ["group:hr"],
                    "exclude_stale": True,
                }
            ]
        )
    )

    rc = main(["eval", str(out), "--gold", str(gold), "--acl", "group:all", "-k", "5"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["recall"] == 1.0
    assert payload["acl_leaks"] == []


def test_leak_command_exit_codes(tmp_path, capsys):
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps({"<<EMAIL_1>>": "carol@acme.example"}))
    clean = tmp_path / "clean.txt"
    clean.write_text("call <<EMAIL_1>>\n")
    dirty = tmp_path / "dirty.txt"
    dirty.write_text("call carol@acme.example\n")

    assert main(["leak", str(mapping), str(clean)]) == 0
    capsys.readouterr()
    assert main(["leak", str(mapping), str(dirty)]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["answers"] == 1
    assert payload["leaks"]


def test_style_command_writes_pairs(corpus_tree, tmp_path, capsys):
    out = tmp_path / "out"
    _build(corpus_tree, tmp_path, out)
    capsys.readouterr()

    style_dir = tmp_path / "style-data"
    rc = main(["style", str(out), "-o", str(style_dir), "--min-chars", "20", "--valid-frac", "0.1"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["train"] == 1
    assert payload["valid"] == 0
    assert payload["out"] == str(style_dir)
    assert (style_dir / "train.jsonl").exists()


def test_lora_command_prints_the_training_command(capsys):
    rc = main(["lora", "--model", "m", "--data", "d", "--iters", "5"])
    assert rc == 0
    printed = capsys.readouterr().out
    assert printed.startswith("mlx_lm lora --model m --train --data d")
    assert "--iters 5" in printed


# --- error paths ----------------------------------------------------------


def test_build_without_input_exits_with_usage_error():
    with pytest.raises(SystemExit) as exc:
        main(["build"])
    assert exc.value.code == 2


def test_search_on_a_missing_corpus_fails(tmp_path, capsys):
    assert main(["search", str(tmp_path / "nope"), "query"]) == 2
    assert "no chunks.jsonl" in capsys.readouterr().err


def test_eval_on_a_missing_corpus_fails(tmp_path, capsys):
    assert main(["eval", str(tmp_path), "--gold", str(tmp_path / "nope.json")]) == 2
    assert "no chunks.jsonl" in capsys.readouterr().err


def test_leak_with_a_missing_mapping_fails(tmp_path, capsys):
    assert main(["leak", str(tmp_path / "nope.json"), str(tmp_path / "answers.txt")]) == 2
    assert "mapping file not found" in capsys.readouterr().err


def test_style_on_a_missing_corpus_fails(tmp_path, capsys):
    assert main(["style", str(tmp_path / "nope")]) == 2
    assert "no corpus.jsonl" in capsys.readouterr().err


def test_lora_with_a_non_integer_iters_exits():
    with pytest.raises(SystemExit) as exc:
        main(["lora", "--iters", "not-an-int"])
    assert exc.value.code == 2


# --- entry points ---------------------------------------------------------


def test_module_entrypoint_runs(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["corpuskit", "lora", "--iters", "7"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("corpuskit", run_name="__main__")
    assert exc.value.code == 0
    assert "--iters 7" in capsys.readouterr().out


def test_cli_main_guard_runs(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["corpuskit", "lora"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("corpuskit.cli", run_name="__main__")
    assert exc.value.code == 0
    assert "mlx_lm lora" in capsys.readouterr().out


def test_subprocess_module_invocation(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "corpuskit", "lora", "--iters", "3"], capture_output=True, text=True, cwd=str(tmp_path)
    )
    assert proc.returncode == 0
    assert "mlx_lm lora" in proc.stdout


def test_subprocess_reports_a_usage_error(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "corpuskit", "build"], capture_output=True, text=True, cwd=str(tmp_path)
    )
    assert proc.returncode == 2
    assert "usage:" in proc.stderr


def test_build_on_a_missing_input_directory_fails(tmp_path, capsys):
    assert main(["build", str(tmp_path / "nope"), "-o", str(tmp_path / "out")]) == 2
    assert "input directory not found" in capsys.readouterr().err


def test_build_with_invalid_acl_json_fails(corpus_tree, tmp_path, capsys):
    bad = tmp_path / "acl.json"
    bad.write_text("{not json")
    rc = main(["build", str(corpus_tree), "-o", str(tmp_path / "out"), "--acl", str(bad)])
    assert rc == 2
    assert "could not read --acl" in capsys.readouterr().err


def test_build_with_a_missing_names_file_fails(corpus_tree, tmp_path, capsys):
    rc = main(["build", str(corpus_tree), "-o", str(tmp_path / "out"), "--names", str(tmp_path / "nope.txt")])
    assert rc == 2
    assert "--names file not found" in capsys.readouterr().err


def test_search_with_an_empty_principal_fails(corpus_tree, tmp_path, capsys):
    out = tmp_path / "out"
    _build(corpus_tree, tmp_path, out)
    capsys.readouterr()
    assert main(["search", str(out), "holiday", "--as", "  "]) == 2
    assert "--as principals must not be empty" in capsys.readouterr().err


def test_eval_with_an_empty_acl_principal_fails(corpus_tree, tmp_path, capsys):
    out = tmp_path / "out"
    _build(corpus_tree, tmp_path, out)
    capsys.readouterr()
    assert main(["eval", str(out), "--acl", " "]) == 2
    assert "--acl principals must not be empty" in capsys.readouterr().err


def test_eval_with_a_gold_file_that_is_not_a_list_fails(corpus_tree, tmp_path, capsys):
    out = tmp_path / "out"
    _build(corpus_tree, tmp_path, out)
    capsys.readouterr()
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps({"question": "x"}))
    assert main(["eval", str(out), "--gold", str(gold)]) == 2
    assert "must be a list of objects" in capsys.readouterr().err


def test_eval_with_a_gold_item_missing_question_fails(corpus_tree, tmp_path, capsys):
    out = tmp_path / "out"
    _build(corpus_tree, tmp_path, out)
    capsys.readouterr()
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps([{"expected": ["a"]}]))
    assert main(["eval", str(out), "--gold", str(gold)]) == 2
    assert "must be a list of objects" in capsys.readouterr().err


def test_leak_with_a_mapping_that_is_not_an_object_fails(tmp_path, capsys):
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps(["not", "an", "object"]))
    answers = tmp_path / "answers.txt"
    answers.write_text("hello\n")
    assert main(["leak", str(mapping), str(answers)]) == 2
    assert "mapping must be a JSON object" in capsys.readouterr().err


def test_eval_with_a_missing_gold_file_fails(corpus_tree, tmp_path, capsys):
    out = tmp_path / "out"
    _build(corpus_tree, tmp_path, out)
    capsys.readouterr()
    assert main(["eval", str(out), "--gold", str(tmp_path / "nope.json")]) == 2
    assert "--gold file not found" in capsys.readouterr().err


def test_eval_with_an_unparseable_gold_file_fails(corpus_tree, tmp_path, capsys):
    out = tmp_path / "out"
    _build(corpus_tree, tmp_path, out)
    capsys.readouterr()
    gold = tmp_path / "gold.json"
    gold.write_text("{not json")
    assert main(["eval", str(out), "--gold", str(gold)]) == 2
    assert "could not parse --gold" in capsys.readouterr().err


def test_leak_with_an_unparseable_mapping_fails(tmp_path, capsys):
    mapping = tmp_path / "map.json"
    mapping.write_text("{not json")
    answers = tmp_path / "answers.txt"
    answers.write_text("hello\n")
    assert main(["leak", str(mapping), str(answers)]) == 2
    assert "could not parse mapping" in capsys.readouterr().err


def test_style_with_an_unparseable_corpus_fails(tmp_path, capsys):
    corpus_dir = tmp_path / "out"
    corpus_dir.mkdir()
    (corpus_dir / "corpus.jsonl").write_text("{not json\n")
    assert main(["style", str(corpus_dir), "-o", str(tmp_path / "style")]) == 2
    assert "could not parse" in capsys.readouterr().err
