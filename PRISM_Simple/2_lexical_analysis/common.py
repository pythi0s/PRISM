"""Small helpers shared by the two lexical-analysis scripts."""

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def load_data():
    """Read the PRs and Jira tickets made by 1_data_generation/generate_data.py."""
    if not (DATA_DIR / "pull_requests.csv").exists():
        raise SystemExit("No data found. Run 1_data_generation/generate_data.py first.")
    with (DATA_DIR / "pull_requests.csv").open(encoding="utf-8") as f:
        prs = list(csv.DictReader(f))
    with (DATA_DIR / "jira_tickets.csv").open(encoding="utf-8") as f:
        tickets = {t["id"]: t for t in csv.DictReader(f)}
    for pr in prs:
        pr["is_aligned"] = int(pr["is_aligned"])
        pr["is_high_risk"] = int(pr["is_high_risk"])
        pr["files"] = " ".join(json.loads(pr["files_changed"]))
    return prs, tickets


def tokenize(text):
    """Lower-case words made of letters only: 'src/auth/handler_0.py' -> ['src', 'auth', 'handler', 'py'].

    Ticket/PR IDs such as 'PROJ-42-train-easy-3' are removed first, so a match can never
    come from a shared ticket ID - only from what the text actually says.
    """
    text = re.sub(r"\b(?:PROJ|PR)-[\w-]+", " ", text, flags=re.IGNORECASE)
    return re.findall(r"[a-z]+", text.lower())


def jira_text(ticket):
    return f"{ticket['title']}. {ticket['description']}"


def pr_text(pr, include_files=True):
    parts = [pr["title"], pr["description"], pr["code_change_summary"]]
    if include_files:
        parts.append(pr["files"])
    return ". ".join(parts)
