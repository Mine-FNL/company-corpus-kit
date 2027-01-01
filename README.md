# company-corpus-kit
[![CI](https://github.com/Mine-FNL/company-corpus-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/Mine-FNL/company-corpus-kit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/Mine-FNL/company-corpus-kit/blob/main/LICENSE)
[![Docs](https://img.shields.io/badge/docs-site-blue)](https://mine-fnl.github.io/company-corpus-kit/)

Turn a company's **email archive + document tree** into a redacted, ACL-tagged,
chunked corpus for a **local** RAG stack — plus reply pairs for a small **style**
LoRA.

Zero dependencies at the core (stdlib only; `.pdf` needs `pypdf`).

## Why not "fine-tune a model on our emails"?

Because that is the wrong tool for knowledge:

| | RAG (this repo builds the index) | Fine-tune |
|---|---|---|
| freshness | a new document is in the index in seconds | retrain |
| provenance | every answer cites a `doc_id` | no citation |
| revocation | delete the chunk — it is gone | cannot unlearn |
| PII | redacted before it ever hits the index | baked into the weights |
| cost | bytes of disk | GPU hours |

Fine-tuning *does* win for **style** — drafting replies in the company's voice.
So this repo does both, but for two different jobs:

- `build` → **RAG corpus** (the knowledge path)
- `style` → **reply pairs** → MLX LoRA (the voice path)

## Quickstart

```bash
python -m pip install -e ".[dev]"       # or just: PYTHONPATH=src python -m corpuskit
python examples/demo.py                 # generates a fake company and runs every gate
pytest -q
```

Real run:

```bash
corpuskit build /path/to/company -o out --acl acl.json --names names.txt
corpuskit search out "what is the holiday policy" --as group:hr -k 5 --exclude-stale
corpuskit eval out --gold gold.json --acl group:all
corpuskit leak redaction-map.json answers.txt
corpuskit style out -o style-data
corpuskit lora --model mlx-community/Qwen2.5-7B-Instruct-4bit --data style-data
```

## What `build` reads

- **Mail**: Maildir (`cur/ new/ tmp/`), mbox, loose `.eml`
- **Docs**: `.docx` (zip+XML, no deps), `.xlsx`, `.pptx` (zip+XML, no deps), `.pdf` (pypdf), `.md`, `.txt`,
  `.html`, `.csv`

For every email it: strips quoted history (`>` blocks, "On … wrote:",
"-----Original Message-----", Outlook headers), drops signatures and mobile
footers, links the thread by `Message-ID` / `In-Reply-To` / `References`, then
redacts.

## Redaction

Deterministic regex classes: `EMAIL`, `PHONE`, `CARD` (Luhn-checked), `IBAN`,
`IPV4`, `DOB`, and optional `PERSON` (from `--names`).

```
carol@acme.example  ->  <<EMAIL_1>>
+15125550143        ->  <<PHONE_1>>
```

Tokens are stable across the whole corpus (same value ⇒ same token). The
token → original mapping is written to a **separate** file (`--mapping`,
default `../redaction-map.json`, chmod 600) that is *not* in the corpus
directory and must never be committed. `out/redaction-tokens.json` holds the
token list only.

## ACLs

`acl.json`:

```json
{
  "default": ["group:all"],
  "rules": [
    {"glob": "docs/hr/salaries.csv", "acl": ["group:hr"]},
    {"glob": "docs/hr/**",            "acl": ["group:hr", "group:legal"]}
  ],
  "stale": ["docs/hr/handbook-2023.md"]
}
```

- Rules are evaluated **first match wins** — put specific globs before broad ones.
- `*` means public; otherwise a chunk is visible only if the caller's principals
  intersect the chunk ACL.
- `stale` marks documents as `superseded`: the index can exclude them.

## The gates (`eval`)

RAG fails silently, so the repo ships its own gates and never lets an answer out
without evidence:

| gate | what it answers |
|---|---|
| `citation_score` | recall@k / MRR — does the right doc_id come back for a gold question? |
| `acl_leak_check` | can a principal retrieve a chunk it is not allowed to see? |
| `leakage_check` | does any answer contain a pre-redaction value (PII leaking back in)? |
| stale exclusion | after a doc is superseded, does the old one stop being returned? |

Gold set: `[{question, expected: [doc_id], principals, exclude_stale}]`.

## Data schema

`corpus.jsonl` (one record per email or document):

```json
{"id": "...", "kind": "email|doc", "source": "docs/hr/handbook.md",
 "date": "", "subject": "", "participants": ["<<EMAIL_1>>"],
 "sender": "<<EMAIL_1>>", "thread_id": "", "acl": ["group:hr"],
 "status": "active|superseded", "text": "..."}
```

`chunks.jsonl` carries `id` (`<doc_id>#<n>`), `doc_id`, `kind`, `source`,
`date`, `thread_id`, `acl`, `status` and `text` (≤ 1500 chars, 200-char
overlap). `subject`, `participants` and `sender` stay in `corpus.jsonl` only.

## Style LoRA

`style` builds `(prompt, completion)` pairs from real threads — message A
answered by message B from a different person. Output is MLX-LM JSONL
(`train.jsonl` / `valid.jsonl`). `corpuskit lora` prints the training command.

Train the **style** adapter on a small instruct model, then serve the base
model + adapter and keep the RAG index as the knowledge source. Never fine-tune
on the corpus to "teach" facts.

## Design notes

- Dependency-free core so it runs on a locked-down machine.
- Email bodies are the redacted corpus; `--no-redact` exists only for testing
  with synthetic data.
- Chunking is paragraph-aware; no semantics, no embedder — that is the next
  layer (swap `Index` for a vector store, keep the ACL filter).
- `Index` is a BM25 reference implementation so the evals need no vector DB.

## Limits

- No Outlook `.msg`; no encrypted PDFs.
- PII detection is pattern-based — names without `--names`, addresses and
  free-form personal data are missed. Review before indexing real HR data.
- ACLs are path-based, not per-message participant-based (extend `acl_for`).

MIT.
