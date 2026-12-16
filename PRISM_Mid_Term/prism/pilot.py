"""Pilot benchmark check (report Chapter 6): TF-IDF cosine only, training partition only, no model."""

from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

from .data import DIFFICULTIES, tokens
from .features import issue_text

PILOT_PER_DIFFICULTY = 100
MISALIGNMENT_TYPES = ("none", "partial", "unrelated", "vague")


def pilot_text(row):
    # Text fields only; file paths are measured separately by the module-to-path feature.
    return ". ".join(str(row.get(name) or "") for name in ("title", "description", "code_change_summary"))


def pilot_sample(rows, per_difficulty=PILOT_PER_DIFFICULTY):
    sample = []
    for difficulty in DIFFICULTIES:
        subset = sorted((row for row in rows if row["split"] == "train" and row["difficulty"] == difficulty),
                        key=lambda row: row["created_date"])
        if len(subset) < per_difficulty:
            raise ValueError(f"Need {per_difficulty} training PRs per difficulty; generate more records")
        sample.extend(subset[:per_difficulty])
    return sample


def run_pilot(rows, tickets, per_difficulty=PILOT_PER_DIFFICULTY):
    sample = pilot_sample(rows, per_difficulty)
    lookup = {ticket["id"]: ticket for ticket in tickets}
    corpus = [issue_text(ticket) for ticket in tickets if ticket["split"] == "train"]
    corpus += [pilot_text(row) for row in rows if row["split"] == "train"]
    vectorizer = TfidfVectorizer(tokenizer=tokens, token_pattern=None, lowercase=False).fit(corpus)
    jira = vectorizer.transform([issue_text(lookup[row["jira_id"]]) for row in sample])
    prs = vectorizer.transform([pilot_text(row) for row in sample])
    cosine = np.asarray(jira.multiply(prs).sum(axis=1)).ravel()

    by_difficulty = []
    for difficulty in (*DIFFICULTIES, "all"):
        index = [i for i, row in enumerate(sample) if difficulty == "all" or row["difficulty"] == difficulty]
        labels = [sample[i]["is_aligned"] for i in index]
        by_difficulty.append({
            "difficulty": difficulty, "prs": len(index), "aligned": sum(labels),
            "misaligned": len(labels) - sum(labels),
            "high_risk_share": float(np.mean([sample[i]["is_high_risk"] for i in index])),
            "roc_auc": float(roc_auc_score(labels, cosine[index])),
        })
    counts = Counter(row["misalignment_type"] for row in sample)
    by_type = [{"misalignment_type": kind, "prs": counts.get(kind, 0),
                "mean_cosine": float(np.mean([c for c, row in zip(cosine, sample)
                                              if row["misalignment_type"] == kind])) if counts.get(kind) else 0.0}
               for kind in MISALIGNMENT_TYPES]
    return {"sample_size": len(sample), "per_difficulty": per_difficulty,
            "partition": "train", "feature": "tfidf_cosine (Jira title+description vs PR title+description+summary)",
            "by_difficulty": by_difficulty, "by_misalignment_type": by_type,
            "cosines": [float(value) for value in cosine], "pr_ids": [row["pr_id"] for row in sample]}
