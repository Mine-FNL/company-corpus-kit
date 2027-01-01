import json
from email.message import EmailMessage
from pathlib import Path

import pytest


def _mail(path: Path, *, msg_id: str, sender: str, to: str, subject: str, date: str, body: str, refs=None) -> None:
    m = EmailMessage()
    m["Message-ID"] = msg_id
    m["From"] = sender
    m["To"] = to
    m["Subject"] = subject
    m["Date"] = date
    if refs:
        m["References"] = " ".join(refs)
        m["In-Reply-To"] = refs[-1]
    m.set_content(body)
    path.write_bytes(m.as_bytes())


def make_corpus(root: Path) -> Path:
    """A synthetic company tree: maildir thread + hr/eng docs + a superseded doc."""
    md = root / "mail" / "maildir"
    (md / "cur").mkdir(parents=True)
    (md / "new").mkdir(parents=True)
    (md / "tmp").mkdir(parents=True)

    _mail(
        md / "cur" / "1.eml",
        msg_id="<a@corp>",
        sender="Alice Smith <alice.smith@corp.example>",
        to="Bob Jones <bob.jones@corp.example>",
        subject="Invoice 4471 for Acme",
        date="Mon, 05 Jan 2026 09:00:00 +0000",
        body="Hi Bob,\n\nAcme's invoice 4471 is overdue. Their contact is carol@acme.example "
        "and their phone is +15125550143. Can we chase it?\n\n> old quoted line\n> more quotes\n\nAlice",
    )
    _mail(
        md / "cur" / "2.eml",
        msg_id="<b@corp>",
        sender="Bob Jones <bob.jones@corp.example>",
        to="Alice Smith <alice.smith@corp.example>",
        subject="Re: Invoice 4471 for Acme",
        date="Mon, 05 Jan 2026 11:30:00 +0000",
        body="Alice,\n\nI will call Acme today. My direct line is 512-555-0177. "
        "Escalation goes to legal@corp.example if they do not pay by Friday.\n\nBob",
        refs=["<a@corp>"],
    )

    (root / "docs").mkdir(parents=True)
    (root / "docs" / "hr").mkdir()
    (root / "docs" / "eng").mkdir()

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
        "Production releases need two approvals. The on-call rotation is published weekly.\n"
    )

    cfg = {
        "default": ["group:all"],
        "rules": [
            {"glob": "docs/hr/salaries.csv", "acl": ["group:hr"]},
            {"glob": "docs/hr/**", "acl": ["group:hr", "group:legal"]},
            {"glob": "mail/**", "acl": ["group:all"]},
        ],
        "stale": ["docs/hr/handbook-2023.md"],
    }
    (root / "acl.json").write_text(json.dumps(cfg))
    return root


@pytest.fixture()
def corpus_tree(tmp_path):
    return make_corpus(tmp_path / "company")
