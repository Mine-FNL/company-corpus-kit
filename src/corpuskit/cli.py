"""corpuskit command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import pipeline
from . import style as style_mod
from .eval import acl_leak_check, citation_score, leakage_check
from .index import Index


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def _fail(message: str) -> int:
    """Usage-style failure: message on stderr, exit code 2."""
    print(f"corpuskit: error: {message}", file=sys.stderr)
    return 2


def cmd_build(args) -> int:
    root = Path(args.input)
    if not root.is_dir():
        return _fail(f"input directory not found: {args.input}")
    try:
        cfg = pipeline.load_acl(Path(args.acl) if args.acl else None)
    except (OSError, ValueError) as exc:
        return _fail(f"could not read --acl {args.acl}: {exc}")
    names = None
    if args.names:
        names_path = Path(args.names)
        if not names_path.is_file():
            return _fail(f"--names file not found: {args.names}")
        names = [ln.strip() for ln in names_path.read_text().splitlines() if ln.strip()]
    report = pipeline.build(
        root,
        Path(args.out),
        acl_cfg=cfg,
        redact=not args.no_redact,
        names=names,
        max_chars=args.chunk,
        overlap=args.overlap,
        mapping_path=Path(args.mapping) if args.mapping else None,
    )
    _print(report)
    return 0


def cmd_search(args) -> int:
    chunks = Path(args.corpus) / "chunks.jsonl"
    if not chunks.is_file():
        return _fail(f"no chunks.jsonl in corpus directory: {args.corpus}")
    principals = args.as_ or None
    if principals is not None and any(not p.strip() for p in principals):
        return _fail("--as principals must not be empty")
    idx = Index.load(chunks)
    hits = idx.search(args.query, principals=principals, top_k=args.k, exclude_stale=args.exclude_stale)
    for h in hits:
        snip = str(h.get("text", ""))[:200].replace("\n", " ")
        print(f"{h['score']:.4f}  {h['id']:<28} {snip}")
    return 0


def cmd_eval(args) -> int:
    chunks = Path(args.corpus) / "chunks.jsonl"
    if not chunks.is_file():
        return _fail(f"no chunks.jsonl in corpus directory: {args.corpus}")
    if args.acl is not None and any(not p.strip() for p in args.acl):
        return _fail("--acl principals must not be empty")
    gold: list[dict[str, object]] = []
    if args.gold:
        gold_path = Path(args.gold)
        if not gold_path.is_file():
            return _fail(f"--gold file not found: {args.gold}")
        try:
            gold = json.loads(gold_path.read_text())
        except ValueError as exc:
            return _fail(f"could not parse --gold {args.gold}: {exc}")
        if not isinstance(gold, list) or any(not isinstance(g, dict) or "question" not in g for g in gold):
            return _fail("--gold must be a list of objects, each with a 'question'")
    idx = Index.load(chunks)
    out = citation_score(idx, gold, top_k=args.k)
    if args.acl:  # which principals do we simulate?
        out["acl_leaks"] = acl_leak_check(idx, args.acl, top_k=args.k)
    _print(out)
    return 0


def cmd_leak(args) -> int:
    mapping_path = Path(args.mapping)
    answers_path = Path(args.answers)
    for label, path in (("mapping", mapping_path), ("answers", answers_path)):
        if not path.is_file():
            return _fail(f"{label} file not found: {path}")
    try:
        mapping = json.loads(mapping_path.read_text())
    except ValueError as exc:
        return _fail(f"could not parse mapping {args.mapping}: {exc}")
    if not isinstance(mapping, dict):
        return _fail("mapping must be a JSON object of token -> original value")
    answers = [ln.rstrip("\n") for ln in answers_path.read_text().splitlines() if ln.strip()]
    hits = leakage_check(answers, mapping)
    _print({"answers": len(answers), "leaks": hits})
    return 1 if hits else 0


def cmd_style(args) -> int:
    corpus_path = Path(args.corpus) / "corpus.jsonl"
    if not corpus_path.is_file():
        return _fail(f"no corpus.jsonl in corpus directory: {args.corpus}")
    try:
        corpus = [json.loads(ln) for ln in corpus_path.read_text().splitlines() if ln.strip()]
    except ValueError as exc:
        return _fail(f"could not parse {corpus_path}: {exc}")
    pairs = style_mod.reply_pairs(corpus, min_chars=args.min_chars)
    counts = style_mod.write_pairs(pairs, Path(args.out), valid_frac=args.valid_frac)
    _print(dict(counts, out=args.out))
    return 0


def cmd_lora(args) -> int:
    print(style_mod.lora_command(args.model, args.data, args.iters))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="corpuskit", description="Local company-corpus pipeline for RAG + style LoRA.")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="ingest a mail/doc tree into a redacted chunked corpus")
    b.add_argument("input")
    b.add_argument("-o", "--out", default="out")
    b.add_argument("--acl", help="acl.json: {default, rules[{glob, acl}], stale[glob]}")
    b.add_argument("--names", help="one person name per line (optional person redaction)")
    b.add_argument("--mapping", help="where to write redaction-map.json (keep it out of the corpus)")
    b.add_argument("--no-redact", action="store_true")
    b.add_argument("--chunk", type=int, default=pipeline.DEFAULT_CHUNK)
    b.add_argument("--overlap", type=int, default=pipeline.DEFAULT_OVERLAP)
    b.set_defaults(func=cmd_build)

    s = sub.add_parser("search", help="BM25 query with ACL filtering")
    s.add_argument("corpus")
    s.add_argument("query")
    s.add_argument("--as", dest="as_", action="append", help="principal, e.g. group:hr (repeatable)")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--exclude-stale", action="store_true")
    s.set_defaults(func=cmd_search)

    e = sub.add_parser("eval", help="citation recall@k on a gold question set")
    e.add_argument("corpus")
    e.add_argument(
        "--gold", help="gold.json: [{question, expected[], principals[], exclude_stale, must_not_include[]}]"
    )
    e.add_argument("--acl", action="append", help="simulate these principals and check ACL leaks")
    e.add_argument("-k", type=int, default=5)
    e.set_defaults(func=cmd_eval)

    lk = sub.add_parser("leak", help="does any answer contain a pre-redaction value?")
    lk.add_argument("mapping")
    lk.add_argument("answers")
    lk.set_defaults(func=cmd_leak)

    st = sub.add_parser("style", help="build (prompt, completion) reply pairs for a style LoRA")
    st.add_argument("corpus")
    st.add_argument("-o", "--out", default="style-data")
    st.add_argument("--min-chars", type=int, default=80)
    st.add_argument("--valid-frac", type=float, default=0.1)
    st.set_defaults(func=cmd_style)

    lo = sub.add_parser("lora", help="print the mlx_lm LoRA training command")
    lo.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    lo.add_argument("--data", default="style-data")
    lo.add_argument("--iters", type=int, default=300)
    lo.set_defaults(func=cmd_lora)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
