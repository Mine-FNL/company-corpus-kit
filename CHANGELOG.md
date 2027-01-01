# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- GitHub Pages docs site (`docs/`) with a workflow that publishes it to `gh-pages`, a docs badge in the README, and the site set as the repository homepage.
- Test suite expansion: 98 tests covering the CLI, extraction, redaction, ingestion, style and the eval gates (line coverage 63% → 99%), with `pytest-cov` in the `dev` extra and a coverage gate in CI.
- `ruff` configuration (line length 120, target `py39`, rules `E`, `F`, `W`, `I`, `UP`, `B`), a CI `lint` job running `ruff check .` and `ruff format --check .`, and the lint fixes themselves.
- `py.typed` marker, `from __future__ import annotations` in every module, and return type hints on the two `__init__` methods that lacked them.
- Packaging metadata: authors, keywords, classifiers and project URLs.

### Fixed

- `--gold` help text now lists `exclude_stale` alongside `must_not_include`.
- README: the `eval` example uses the `--acl` flag the parser accepts, and the `chunks.jsonl` field list matches the records the builder writes.

## [0.1.0] - 2027-01-01

### Added

- Initial release of `corpuskit`.
- `build` — ingests Maildir, mbox and loose `.eml` plus `.docx`, `.xlsx`, `.pdf`, `.md`, `.txt`, `.html` and `.csv` into a redacted, ACL-tagged, chunked corpus (`corpus.jsonl`, `chunks.jsonl`).
- Deterministic redaction for `EMAIL`, `PHONE`, `CARD` (Luhn-checked), `IBAN`, `IPV4`, `DOB` and optional `PERSON`, with the token → original mapping written outside the corpus directory.
- `search` — BM25 retrieval with ACL filtering and stale-document exclusion.
- `eval` — citation recall@k / MRR, ACL-leak, PII-leakage and stale-exclusion gates.
- `leak` — checks answers against the redaction mapping.
- `style` / `lora` — reply pairs as MLX-LM JSONL, plus the training command.
- Community health files (code of conduct, contributing, security policy, issue and pull-request templates) and README badges.

[Unreleased]: https://github.com/Mine-FNL/company-corpus-kit/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Mine-FNL/company-corpus-kit/releases/tag/v0.1.0
