"""End-to-end demo: generate a tiny fake company, build the corpus, run the gates.

python examples/demo.py            # uses ./demo-data
"""

from __future__ import annotations

import json
import sys
from email.message import EmailMessage
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from corpuskit import pipeline  # noqa: E402
from corpuskit.eval import acl_leak_check, citation_score, leakage_check  # noqa: E402
from corpuskit.index import Index  # noqa: E402
from corpuskit.style import reply_pairs, write_pairs  # noqa: E402

DEMO = ROOT / "demo-data"


def _mail(path: Path, **kw) -> None:
    m = EmailMessage()
    m["Message-ID"] = kw["msg_id"]
    m["From"] = kw["sender"]
    m["To"] = kw["to"]
    m["Subject"] = kw["subject"]
    m["Date"] = kw["date"]
    if kw.get("refs"):
        m["References"] = " ".join(kw["refs"])
        m["In-Reply-To"] = kw["refs"][-1]
    m.set_content(kw["body"])
    path.write_bytes(m.as_bytes())


def make_company(root: Path) -> Path:
    md = root / "mail" / "maildir"
    for sub in ("cur", "new", "tmp"):
        (md / sub).mkdir(parents=True, exist_ok=True)
    _mail(
        md / "cur" / "1.eml",
        msg_id="<a@corp>",
        sender="Alice Smith <alice.smith@corp.example>",
        to="Bob Jones <bob.jones@corp.example>",
        subject="Invoice 4471 for Acme",
        date="Mon, 05 Jan 2026 09:00:00 +0000",
        body="Hi Bob,\n\nAcme's invoice 4471 is overdue. Their contact is carol@acme.example "
        "and their phone is +15125550143. Can we chase it?\n\n> old quoted line\n\nAlice",
    )
    _mail(
        md / "cur" / "2.eml",
        msg_id="<b@corp>",
        sender="Bob Jones <bob.jones@corp.example>",
        to="Alice Smith <alice.smith@corp.example>",
        subject="Re: Invoice 4471 for Acme",
        date="Mon, 05 Jan 2026 11:30:00 +0000",
        refs=["<a@corp>"],
        body="Alice,\n\nI will call Acme today. My direct line is 512-555-0177. "
        "Escalation goes to legal@corp.example if they do not pay by Friday.\n\nBob",
    )

    (root / "docs" / "hr").mkdir(parents=True)
    (root / "docs" / "eng").mkdir(parents=True)
    (root / "docs" / "hr" / "salaries.csv").write_text(
        "employee,email,salary\nAlice Smith,alice.smith@corp.example,185000\nBob Jones,bob.jones@corp.example,92000\n"
    )
    (root / "docs" / "hr" / "handbook.md").write_text(
        "# Handbook\n\nThe company holiday policy allows 25 days of paid leave per year. "
        "Requests go to the HR team. Payroll runs on the 25th.\n"
    )
    (root / "docs" / "hr" / "handbook-2023.md").write_text(
        "# Handbook 2023\n\nThe company holiday policy allowed 20 days of paid leave per year.\n"
    )
    (root / "docs" / "eng" / "deploy.md").write_text(
        "# Deploy runbook\n\nThe staging cluster restarts every night at 02:00 UTC. "
        "Production releases need two approvals.\n"
    )

    (root / "acl.json").write_text(
        json.dumps(
            {
                "default": ["group:all"],
                "rules": [
                    {"glob": "docs/hr/salaries.csv", "acl": ["group:hr"]},
                    {"glob": "docs/hr/**", "acl": ["group:hr", "group:legal"]},
                ],
                "stale": ["docs/hr/handbook-2023.md"],
            },
            indent=1,
        )
    )
    return root


def main() -> int:
    company = make_company(DEMO / "company")
    out = DEMO / "out"
    cfg = pipeline.load_acl(company / "acl.json")
    report = pipeline.build(company, out, acl_cfg=cfg, mapping_path=DEMO / "redaction-map.json")
    print("build:", json.dumps(report))

    idx = Index.load(out / "chunks.jsonl")
    print("\nsearch as group:all  ->", [h["source"] for h in idx.search("holiday policy", ["group:all"], 5)])
    print("search as group:hr   ->", [h["source"] for h in idx.search("holiday policy", ["group:hr"], 5)])
    print(
        "stale excluded?      ->",
        all(
            h["status"] == "active"
            for h in idx.search("holiday policy paid leave", ["group:hr"], 5, exclude_stale=True)
        ),
    )
    print("acl leaks for all    ->", acl_leak_check(idx, ["group:all"]))

    docs = {
        d["source"]: d["id"]
        for d in (json.loads(ln) for ln in (out / "corpus.jsonl").read_text().splitlines() if ln.strip())
    }
    gold = [
        {
            "question": "when does the staging cluster restart",
            "expected": [docs["docs/eng/deploy.md"]],
            "principals": ["group:all"],
        }
    ]
    print("\ncitation:", json.dumps({k: v for k, v in citation_score(idx, gold).items() if k != "rows"}))

    corpus = [json.loads(ln) for ln in (out / "corpus.jsonl").read_text().splitlines() if ln.strip()]
    pairs = reply_pairs(corpus, min_chars=20)
    print("style pairs:", write_pairs(pairs, DEMO / "style-data"))

    mapping = json.loads((DEMO / "redaction-map.json").read_text())
    print("leak check (clean):", leakage_check(["see <<EMAIL_1>> for details"], mapping))
    print("leak check (dirty):", len(leakage_check(["mail carol@acme.example"], mapping)), "hit(s)")
    print(f"\nall good — try the CLI:  corpuskit search {out} 'holiday policy' --as group:hr")
    return 0


if __name__ == "__main__":
    sys.exit(main())
