"""
PRISM - Step 1: Synthetic data generation
==========================================

Creates a fake but realistic set of Jira tickets and Pull Requests (PRs).
Each PR is linked to a Jira ticket. Most links are correct, but some are wrong
on purpose so that we can test whether PRISM detects the mismatch.

    Misalignment types
      none      - PR is linked to the correct ticket                  (aligned)
      partial   - PR is linked to a different task in the SAME module  (hard to spot)
      unrelated - PR is linked to a ticket from a DIFFERENT module    (easy to spot)
      vague     - PR text says nothing useful ("Maintenance")

    Difficulty levels (how hard the benchmark is)
      easy   - few partial mismatches, almost no typos, no label noise
      medium - more partial mismatches, some typos, 2% wrong labels
      hard   - mostly partial mismatches, many typos, 5% wrong labels

Every PR also gets a hidden "risk" story: three secret variables (complexity,
author familiarity, propensity) decide the chance the PR is high risk. Only the
visible effects (lines added, files changed, comments, ...) go into the PR file.
The secret variables go to a separate audit file that models must never read.

Output (in ../data/):
    jira_tickets.csv    the tickets
    pull_requests.csv   the PRs with labels   (this is what models read)
    audit_hidden.csv    hidden truth          (never used by models)

Run:
    python generate_data.py                 # seed 42, 500 PRs per difficulty
    python generate_data.py --seed 7        # a different, but repeatable, dataset
"""

import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data"

# ---------------------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------------------

# Data is split by TIME: the oldest 60% of PRs are for training, the newest 20% for testing.
SPLITS = ["train", "selection", "calibration", "threshold", "test"]
SPLIT_FRACTIONS = [0.60, 0.10, 0.05, 0.05, 0.20]
TASKS_PER_SPLIT = [72, 12, 6, 6, 24]   # each task appears in exactly one split (no leakage)

DIFFICULTIES = {
    #          share of mismatches   chance of a    chance the label
    #          that are "partial"    typo/noise     is flipped (noise)
    "easy":   {"partial": 0.10, "text_noise": 0.02, "label_noise": 0.00},
    "medium": {"partial": 0.45, "text_noise": 0.10, "label_noise": 0.02},
    "hard":   {"partial": 0.75, "text_noise": 0.25, "label_noise": 0.05},
}
MISMATCH_RATE = 0.35   # about 35% of PRs get a wrong (or vague) link

MODULES = ["auth", "database", "email", "search", "billing", "storage"]

# Each operation has a Jira wording and a PR wording that MEANS the same thing
# but uses different words. This is what makes simple word matching struggle.
OPERATIONS = [
    ("refresh expired credentials", "renew stale access tokens"),
    ("validate incoming requests", "check submitted payloads"),
    ("retry failed transactions", "repeat unsuccessful operations"),
    ("remove duplicate records", "deduplicate repeated entries"),
    ("paginate large result sets", "return long collections in pages"),
    ("cache frequent lookups", "reuse commonly requested results"),
    ("sanitize untrusted input", "clean externally supplied values"),
    ("export historical activity", "download past event records"),
    ("schedule delayed processing", "queue deferred background work"),
    ("notify administrators of errors", "alert operators about failures"),
    ("enforce per-user quotas", "limit individual resource consumption"),
    ("restore deleted resources", "recover previously removed objects"),
    ("rotate encryption keys", "replace cryptographic secrets safely"),
    ("cancel pending operations", "stop unfinished requests"),
    ("verify resource ownership", "confirm who controls each object"),
    ("compress archived content", "reduce stored historical data size"),
    ("merge concurrent updates", "reconcile simultaneous modifications"),
    ("expire inactive sessions", "close connections with no recent activity"),
    ("audit privileged actions", "record sensitive administrator changes"),
    ("route regional traffic", "direct requests to nearby regions"),
]

# Words that are randomly swapped for a synonym, so no two texts look identical.
SYNONYMS = {
    "service": ["service", "component", "subsystem"],
    "change": ["change", "update", "modification"],
    "preserve": ["preserve", "retain", "maintain"],
    "existing": ["existing", "current", "previous"],
    "behavior": ["behavior", "functionality", "operation"],
    "request": ["request", "call", "operation"],
    "compatible": ["compatible", "consistent", "backward compatible"],
    "coverage": ["coverage", "tests", "checks"],
}
SYNONYM_PATTERN = re.compile(r"\b(" + "|".join(SYNONYMS) + r")\b", re.IGNORECASE)


def swap_synonyms(text, rng):
    """Replace known words with a random synonym (keeps capital letters)."""
    def replace(match):
        word = match.group()
        new_word = rng.choice(SYNONYMS[word.lower()])
        return new_word.capitalize() if word.istitle() else new_word
    return SYNONYM_PATTERN.sub(replace, text)


# ---------------------------------------------------------------------------
# 2. Generate Jira tickets and PRs
# ---------------------------------------------------------------------------

def generate(seed, records_per_difficulty):
    rng = random.Random(seed)   # a fixed seed makes every run identical

    # A "task" is (module, operation, PR wording). 6 modules x 20 operations = 120 tasks.
    all_tasks = [(module, op, pr_words) for module in MODULES for op, pr_words in OPERATIONS]
    rng.shuffle(all_tasks)

    # Give each split its own set of tasks, so test tasks are never seen in training.
    tasks_in_split = {}
    start = 0
    for split, count in zip(SPLITS, TASKS_PER_SPLIT):
        tasks_in_split[split] = all_tasks[start:start + count]
        start += count

    tickets, prs, hidden = [], [], []
    author_history = {}   # author -> dates of their earlier PRs
    pr_number = 0

    for split_index, split in enumerate(SPLITS):
        # Each split covers a later 40-day window than the previous one.
        split_start = datetime(2026, 1, 1) + timedelta(days=40 * split_index)
        tasks = tasks_in_split[split]

        for difficulty, settings in DIFFICULTIES.items():

            # --- 2a. One Jira ticket per task --------------------------------
            ticket_id_for_task = {}
            for task_index, (module, op, pr_words) in enumerate(tasks):
                ticket_id = f"PROJ-{seed}-{split}-{difficulty}-{task_index}"
                ticket_id_for_task[(module, op)] = ticket_id
                title = rng.choice([
                    f"{module}: {op}",
                    f"{op.capitalize()} in {module}",
                    f"Request: {pr_words} for {module}",
                ])
                description = rng.choice([
                    f"The {module} service must {op}. Preserve existing behavior.",
                    f"Please {pr_words} in {module}. Keep the current interface compatible.",
                    f"Users need the {module} component to {op}; add coverage for failures.",
                ])
                tickets.append({
                    "id": ticket_id,
                    "title": swap_synonyms(title, rng),
                    "description": swap_synonyms(description, rng),
                    "module": module,
                    "created_date": split_start.isoformat(),
                    "split": split,
                    "difficulty": difficulty,
                    "group_id": f"{module}:{op}",
                })

            # --- 2b. PRs for this split and difficulty -----------------------
            if split == "test":   # the last split takes whatever is left after rounding
                pr_count = records_per_difficulty - sum(
                    round(records_per_difficulty * f) for f in SPLIT_FRACTIONS[:-1])
            else:
                pr_count = round(records_per_difficulty * SPLIT_FRACTIONS[split_index])

            for i in range(pr_count):
                pr_number += 1
                module, op, pr_words = rng.choice(tasks)
                correct_ticket = ticket_id_for_task[(module, op)]
                linked_ticket = correct_ticket
                mismatch = "none"

                # Decide whether this PR gets a wrong link, and what kind.
                if rng.random() < MISMATCH_RATE:
                    draw = rng.random()
                    if draw < settings["partial"]:
                        mismatch = "partial"     # same module, different operation
                        candidates = [t for t in tasks if t[0] == module and t[1] != op]
                    elif draw < 0.90:
                        mismatch = "unrelated"   # different module
                        candidates = [t for t in tasks if t[0] != module]
                    else:
                        mismatch = "vague"
                        candidates = []
                    if candidates:
                        wrong = rng.choice(candidates)
                        linked_ticket = ticket_id_for_task[(wrong[0], wrong[1])]
                    else:
                        mismatch = "vague"       # nothing to swap with, so treat as vague

                # PR text uses the PR wording (paraphrase), not the Jira wording.
                title = rng.choice([
                    f"{module}: {pr_words}",
                    f"{pr_words.capitalize()} for {module}",
                    f"{module} change: {op}",
                ])
                description = rng.choice([
                    f"Updated {module} to {pr_words}. Existing interfaces remain compatible.",
                    f"This change will {pr_words} in {module}; callers keep the same contract.",
                    f"For {module}, we now {pr_words}. Added coverage for the new behavior.",
                ])
                title = swap_synonyms(title, rng)
                description = swap_synonyms(description, rng)
                code_summary = f"Adjust {module} handlers to {pr_words}"
                if mismatch == "vague":
                    title, description, code_summary = "Maintenance", "Minor cleanup", "Refactor helpers"

                # Noise: empty description, a typo, or an unrelated extra sentence.
                if rng.random() < settings["text_noise"]:
                    description = rng.choice([
                        "",
                        description.replace("service", "servce"),
                        description + " Also updated unrelated documentation.",
                    ])

                # --- 2c. Hidden risk story -----------------------------------
                complexity = rng.gauss(0, 1)    # bigger, harder change
                familiarity = rng.gauss(0, 1)   # author knows the code well
                propensity = rng.gauss(0, 1)    # other unknown risk factors
                score = -1 + 1.2 * complexity - 0.7 * familiarity + 0.8 * propensity + rng.gauss(0, 0.4)
                risk_probability = 1 / (1 + math.exp(-score))       # sigmoid -> 0..1
                truly_high_risk = int(rng.random() < risk_probability)

                # --- 2d. Visible features (what a real tool could measure) ----
                created = split_start + timedelta(days=1 + i * 25 / max(pr_count, 1))
                author = f"author-{rng.randrange(12)}"
                earlier_prs = [d for d in author_history.get(author, []) if d < created]
                author_history.setdefault(author, []).append(created)

                n_code_files = max(1, min(10, round(3 + complexity + rng.gauss(0, 1))))
                files = [f"src/{module}/handler_{n}.py" for n in range(n_code_files)]
                if rng.random() < 0.65:
                    files.append(f"tests/test_{module}.py")

                lines_added = max(1, round(80 + 35 * complexity + rng.gauss(0, 30)))
                lines_deleted = max(0, round(30 + 15 * complexity + rng.gauss(0, 15)))
                comment_count = max(0, round(4 - familiarity + rng.gauss(0, 2)))

                # Labels (with a small chance of being flipped, like real human mistakes).
                truly_aligned = int(mismatch == "none")
                is_aligned = truly_aligned ^ int(rng.random() < settings["label_noise"])
                is_high_risk = truly_high_risk ^ int(rng.random() < settings["label_noise"])

                pr_id = f"PR-{seed}-{pr_number}"
                prs.append({
                    "pr_id": pr_id,
                    "jira_id": linked_ticket,
                    "title": title,
                    "description": description,
                    "code_change_summary": code_summary,
                    "branch": f"change/{module}",
                    "files_changed": json.dumps(files),
                    "created_date": created.isoformat(),
                    "author": author,
                    "lines_added": lines_added,
                    "lines_deleted": lines_deleted,
                    "files_count": len(files),
                    "critical_file_count": sum("/auth/" in f or "/database/" in f for f in files),
                    "test_files_count": sum(f.startswith("tests/") for f in files),
                    "comment_count": comment_count,
                    "prior_author_prs": len(earlier_prs),
                    "days_since_author_pr": (created - max(earlier_prs)).days if earlier_prs else 30,
                    "is_aligned": is_aligned,
                    "is_high_risk": is_high_risk,
                    "misalignment_type": mismatch,
                    "split": split,
                    "difficulty": difficulty,
                    "group_id": f"{module}:{op}",
                })
                hidden.append({
                    "pr_id": pr_id,
                    "correct_jira_id": "" if mismatch == "vague" else correct_ticket,
                    "clean_is_aligned": truly_aligned,
                    "clean_is_high_risk": truly_high_risk,
                    "latent_complexity": round(complexity, 6),
                    "latent_familiarity": round(familiarity, 6),
                    "latent_propensity": round(propensity, 6),
                    "risk_probability": round(risk_probability, 6),
                })

    return tickets, prs, hidden


# ---------------------------------------------------------------------------
# 3. Sanity checks
# ---------------------------------------------------------------------------

def check(tickets, prs, hidden):
    ticket_by_id = {t["id"]: t for t in tickets}

    # 1. Identifiers are unique.
    assert len(ticket_by_id) == len(tickets), "duplicate ticket ids"
    assert len({p["pr_id"] for p in prs}) == len(prs), "duplicate PR ids"

    # 2. Linked and correct tickets exist, sit in the same split/difficulty,
    #    and were created before the PR (available at review time).
    for pr, truth in zip(prs, hidden):
        for ticket_id in {pr["jira_id"], truth["correct_jira_id"]} - {""}:
            ticket = ticket_by_id.get(ticket_id)
            assert ticket is not None, f"{pr['pr_id']} refers to an unknown ticket"
            assert (ticket["split"], ticket["difficulty"]) == (pr["split"], pr["difficulty"]), \
                "ticket and PR are in different splits or difficulties"
            assert ticket["created_date"] <= pr["created_date"], "ticket created after the PR"

    # 3. Each task group lives in exactly one split (no task seen in both train and test).
    split_of_group = {}
    for record in tickets + prs:
        first_split = split_of_group.setdefault(record["group_id"], record["split"])
        assert first_split == record["split"], f"task {record['group_id']} appears in two splits"

    # 4. Splits are in time order: every train PR is older than every selection PR, etc.
    for earlier, later in zip(SPLITS, SPLITS[1:]):
        last = max(p["created_date"] for p in prs if p["split"] == earlier)
        first = min(p["created_date"] for p in prs if p["split"] == later)
        assert last < first, f"{earlier} split is not older than {later} split"

    # 5. File schema: files_changed is a JSON list of path strings.
    for pr in prs:
        files = json.loads(pr["files_changed"])
        assert isinstance(files, list) and all(isinstance(f, str) for f in files), "bad files_changed"

    # 6. Hidden (audit) columns never appear in the PR file.
    hidden_columns = set(hidden[0]) - {"pr_id"}
    assert not hidden_columns & set(prs[0]), "hidden variables leaked into the PR file"

    # 7. Every split has both classes for both labels.
    for split in SPLITS:
        for label in ("is_aligned", "is_high_risk"):
            assert {p[label] for p in prs if p["split"] == split} == {0, 1}, \
                f"{split} split has only one class of {label}"

    print("All 7 checks passed: unique IDs, valid and available tickets, task groups in one split,")
    print("time-ordered splits, file schema, no hidden-data leak, both classes in every split.")


# ---------------------------------------------------------------------------
# 4. Save and summarise
# ---------------------------------------------------------------------------

def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Generate the PRISM synthetic benchmark.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--records", type=int, default=500, help="PRs per difficulty level")
    args = parser.parse_args()

    tickets, prs, hidden = generate(args.seed, args.records)
    check(tickets, prs, hidden)

    OUTPUT_DIR.mkdir(exist_ok=True)
    save_csv(OUTPUT_DIR / "jira_tickets.csv", tickets)
    save_csv(OUTPUT_DIR / "pull_requests.csv", prs)
    save_csv(OUTPUT_DIR / "audit_hidden.csv", hidden)

    # Fingerprint: same seed -> same hash. Any change to the data -> different hash.
    fingerprint = hashlib.sha256()
    for name in ("jira_tickets.csv", "pull_requests.csv", "audit_hidden.csv"):
        fingerprint.update((OUTPUT_DIR / name).read_bytes())

    print(f"\nSeed {args.seed}: {len(tickets)} Jira tickets, {len(prs)} PRs -> {OUTPUT_DIR}")
    print(f"SHA-256 fingerprint: {fingerprint.hexdigest()}\n")
    print(f"{'difficulty':<10} {'PRs':>5} {'aligned':>8} {'high risk':>10}   misalignment types")
    for difficulty in DIFFICULTIES:
        rows = [p for p in prs if p["difficulty"] == difficulty]
        types = Counter(p["misalignment_type"] for p in rows)
        print(f"{difficulty:<10} {len(rows):>5} {sum(p['is_aligned'] for p in rows):>8} "
              f"{sum(p['is_high_risk'] for p in rows):>10}   {dict(types)}")
    print("\nPRs per split:", dict(Counter(p["split"] for p in prs)))

    example = next(p for p in prs if p["misalignment_type"] == "partial")
    ticket = next(t for t in tickets if t["id"] == example["jira_id"])
    print("\nExample of a 'partial' mismatch (same module, different task):")
    print(f"  Jira : {ticket['title']} | {ticket['description']}")
    print(f"  PR   : {example['title']} | {example['description']}")


if __name__ == "__main__":
    main()
