"""
PRISM - Step 2b: Pilot check with TF-IDF cosine similarity
===========================================================

Question: "Can plain word matching tell correct PR-Jira links from wrong ones,
and does it get worse as the benchmark gets harder?"

What we do (no model is trained):
    1. Take the first 100 TRAINING PRs of each difficulty (300 PRs in total).
    2. Learn TF-IDF word weights from the training data.
    3. For each PR, compute the cosine similarity between
           Jira text  = title + description
           PR text    = title + description + code-change summary
       (file paths are left out here; they have their own feature)
    4. Use that single number as a score and measure ROC-AUC against the
       is_aligned label.  ROC-AUC = 1.0 is perfect, 0.5 is random guessing.

Output: printed tables and ../results/pilot_results.txt

Run:    python pilot_tfidf_check.py
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

from common import RESULTS_DIR, jira_text, load_data, pr_text, tokenize

PRS_PER_DIFFICULTY = 100


def main():
    prs, tickets = load_data()

    # 1. Pilot sample: the oldest 100 training PRs of each difficulty.
    sample = []
    for difficulty in ["easy", "medium", "hard"]:
        train_prs = [p for p in prs if p["split"] == "train" and p["difficulty"] == difficulty]
        train_prs.sort(key=lambda p: p["created_date"])
        sample += train_prs[:PRS_PER_DIFFICULTY]

    # 2. TF-IDF weights learned from training data only.
    train_texts = [jira_text(t) for t in tickets.values() if t["split"] == "train"]
    train_texts += [pr_text(p, include_files=False) for p in prs if p["split"] == "train"]
    tfidf = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False).fit(train_texts)

    # 3. Cosine similarity for each (linked Jira, PR) pair.
    jira_vectors = tfidf.transform([jira_text(tickets[p["jira_id"]]) for p in sample])
    pr_vectors = tfidf.transform([pr_text(p, include_files=False) for p in sample])
    cosine = np.asarray(jira_vectors.multiply(pr_vectors).sum(axis=1)).ravel()

    # 4. ROC-AUC per difficulty.
    lines = ["Table A - How well TF-IDF cosine separates aligned from misaligned PRs", "",
             f"{'difficulty':<10} {'PRs':>4} {'aligned':>8} {'misaligned':>11} {'high-risk':>10} {'ROC-AUC':>8}"]
    for difficulty in ["easy", "medium", "hard", "all"]:
        idx = [i for i, p in enumerate(sample) if difficulty in ("all", p["difficulty"])]
        labels = [sample[i]["is_aligned"] for i in idx]
        high_risk_share = np.mean([sample[i]["is_high_risk"] for i in idx])
        auc = roc_auc_score(labels, cosine[idx])
        lines.append(f"{difficulty:<10} {len(idx):>4} {sum(labels):>8} {len(labels) - sum(labels):>11} "
                     f"{high_risk_share:>10.0%} {auc:>8.3f}")

    # Average cosine per misalignment type.
    lines += ["", "Table B - Average cosine similarity by misalignment type", "",
              f"{'type':<10} {'PRs':>4} {'mean cosine':>12}"]
    for kind in ["none", "partial", "unrelated", "vague"]:
        values = [c for c, p in zip(cosine, sample) if p["misalignment_type"] == kind]
        mean = float(np.mean(values)) if values else 0.0
        lines.append(f"{kind:<10} {len(values):>4} {mean:>12.3f}")

    lines += ["", "Takeaway: word matching works on 'easy' data but drops on 'hard' data,",
              "because 'partial' mismatches share many words with the correct ticket.",
              "This gap is what the bi-encoder and cross-encoder (still in progress) target."]

    report = "\n".join(lines)
    print(report)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "pilot_results.txt").write_text(report + "\n", encoding="utf-8")
    print(f"\nSaved to {RESULTS_DIR / 'pilot_results.txt'}")


if __name__ == "__main__":
    main()
