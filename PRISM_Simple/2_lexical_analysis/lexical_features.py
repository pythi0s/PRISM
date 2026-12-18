"""
PRISM - Step 2a: Lexical and structural features
=================================================

For every PR we compare its text with the text of the Jira ticket it is linked
to, and compute six simple numbers. High values = the PR and ticket "look"
related; low values = probably a wrong link.

    1. tfidf_cosine        How similar are the words, giving rare words more weight?   (0..1)
    2. bm25                Search-engine score: how well does the ticket text "find"
                           this PR? (0 or more, no upper limit)
    3. identifier_overlap  Share of distinct words that appear in both texts (Jaccard, 0..1)
    4. module_path_match   1 if the ticket's module (e.g. "auth") appears in the changed
                           file paths, else 0
    5. branch_overlap      Word overlap between the ticket's module and the branch name (0..1)
    6. missing_description 1 if the PR has an empty description, else 0

IMPORTANT (no data leakage): word statistics (vocabulary, IDF, average length)
are learned from TRAINING data only, then applied to every PR. Ticket IDs are
removed from the text before scoring (see common.tokenize).

Output:  ../results/features.csv  (one row per PR)

Run:     python lexical_features.py
"""

import csv
import math
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer

from common import RESULTS_DIR, jira_text, load_data, pr_text, tokenize


def jaccard(text_a, text_b):
    """|words in both| / |words in either|"""
    a, b = set(tokenize(text_a)), set(tokenize(text_b))
    return len(a & b) / max(1, len(a | b))


class BM25:
    """Okapi BM25, written out so every step can be explained.

    score(query, doc) = sum over query words w of
        IDF(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_length / avg_doc_length))

      tf   = how often w appears in the document
      IDF  = log((N - n + 0.5) / (n + 0.5)),  n = number of training documents containing w
      k1   = 1.5  (repeating a word helps, but with diminishing returns)
      b    = 0.75 (long documents are penalised a little)
    """

    def __init__(self, training_documents, k1=1.5, b=0.75, epsilon=0.25):
        self.k1, self.b = k1, b
        docs = [tokenize(d) for d in training_documents]
        self.avg_doc_length = sum(len(d) for d in docs) / len(docs)
        doc_frequency = Counter(word for d in docs for word in set(d))
        n_docs = len(docs)
        self.idf = {w: math.log(n_docs - n + 0.5) - math.log(n + 0.5) for w, n in doc_frequency.items()}
        # Words found in more than half the documents would get a negative IDF;
        # give them a small positive weight instead (standard BM25Okapi behaviour).
        floor = epsilon * sum(self.idf.values()) / len(self.idf)
        self.idf = {w: (v if v >= 0 else floor) for w, v in self.idf.items()}

    def score(self, query, document):
        doc_words = tokenize(document)
        tf = Counter(doc_words)
        length_norm = 1 - self.b + self.b * len(doc_words) / self.avg_doc_length
        total = 0.0
        for word in tokenize(query):
            f = tf[word]
            total += self.idf.get(word, 0) * f * (self.k1 + 1) / (f + self.k1 * length_norm)
        return total


def main():
    prs, tickets = load_data()

    # --- Learn word statistics from the TRAINING split only ----------------
    train_texts = [jira_text(t) for t in tickets.values() if t["split"] == "train"]
    train_texts += [pr_text(p) for p in prs if p["split"] == "train"]
    tfidf = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False).fit(train_texts)
    bm25 = BM25(train_texts)
    print(f"Learned a vocabulary of {len(tfidf.vocabulary_)} words from {len(train_texts)} training texts.")

    # --- Compute the six features for every PR -----------------------------
    rows = []
    for pr in prs:
        ticket = tickets[pr["jira_id"]]
        j_text, p_text = jira_text(ticket), pr_text(pr)

        # TF-IDF vectors are already unit length, so the dot product IS the cosine similarity.
        j_vec, p_vec = tfidf.transform([j_text, p_text])
        cosine = j_vec.multiply(p_vec).sum()

        rows.append({
            "pr_id": pr["pr_id"],
            "jira_id": pr["jira_id"],
            "tfidf_cosine": round(float(cosine), 6),
            "bm25": round(bm25.score(j_text, p_text), 6),
            "identifier_overlap": round(jaccard(j_text, p_text), 6),
            "module_path_match": int(ticket["module"] in tokenize(pr["files"])),
            "branch_overlap": round(jaccard(ticket["module"], pr["branch"]), 6),
            "missing_description": int(not pr["description"].strip()),
            "is_aligned": pr["is_aligned"],
            "misalignment_type": pr["misalignment_type"],
            "difficulty": pr["difficulty"],
            "split": pr["split"],
        })

    RESULTS_DIR.mkdir(exist_ok=True)
    with (RESULTS_DIR / "features.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {RESULTS_DIR / 'features.csv'}\n")

    # --- Summary: average feature value per misalignment type --------------
    features = ["tfidf_cosine", "bm25", "identifier_overlap", "module_path_match",
                "branch_overlap", "missing_description"]
    print("Average feature value by misalignment type (all PRs):")
    print(f"{'type':<10} {'PRs':>5} " + " ".join(f"{name[:12]:>12}" for name in features))
    for kind in ["none", "partial", "unrelated", "vague"]:
        group = [r for r in rows if r["misalignment_type"] == kind]
        means = [sum(r[name] for r in group) / len(group) for name in features]
        print(f"{kind:<10} {len(group):>5} " + " ".join(f"{m:>12.3f}" for m in means))
    print("\nReading the table: correct links ('none') score highest, 'unrelated' lowest.")
    print("'partial' links sit in between - same module, so words and paths still overlap.")
    print("That middle group is what the bi-encoder and cross-encoder (still in progress) target.")


if __name__ == "__main__":
    main()
