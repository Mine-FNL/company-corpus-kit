# Contributing

Thanks for your interest in improving this project.

## Before you start

- Read the [README](README.md) for what the project does, the data schema and
  the design notes.
- For anything larger than a small fix, open an issue first so the approach
  can be agreed before you spend time on it.

## Development

```bash
python -m pip install -e ".[dev]"      # dev = pytest
python -m pip install -e ".[dev,pdf]"  # add pypdf for .pdf input
pytest -q                              # unit tests
python examples/demo.py                # synthetic company, runs every gate
```

CI runs on every push to `main` and on every pull request, on Python 3.9,
3.10 and 3.12; it installs `.[dev,pdf]`, then runs `pytest -q` and
`python examples/demo.py`.

## Pull requests

- Keep the change focused — one concern per pull request.
- The core is standard library only, so it runs on a locked-down machine;
  keep new core code dependency-free and put anything else behind an
  optional extra.
- Update the README when behaviour, flags or the data schema change.
- Make sure `pytest -q` and `python examples/demo.py` pass.
- Describe what changed and why in the pull request description.

## Never commit real data

The redaction mapping (`--mapping`, default `../redaction-map.json`, written
with mode 600) holds the original values that were redacted and must never be
committed. Use synthetic data in tests, examples and screenshots.

## Reporting bugs and requesting features

Use the issue templates under
[`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/) — they ask for the
details that make a report reproducible.
