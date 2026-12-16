"""Phase 3 lexical and structural alignment features (vocabulary/IDF fitted on training data only)."""

import copy
from collections import Counter

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import parse_files, tokens


FIELDS = ("title", "description", "code_change_summary", "files_changed")
FEATURE_NAMES = ["tfidf_cosine", "bm25", "identifier_overlap", "module_path_match",
                 "branch_overlap", "missing_description"]


def issue_text(ticket):
    return f'{ticket["title"]}. {ticket["description"]}'


def pr_fields(row):
    return [str(row.get(name) or "") if name != "files_changed" else " ".join(parse_files(row[name]))
            for name in FIELDS]


def pr_text(row):
    return ". ".join(pr_fields(row))


def overlap(left, right):
    first, second = set(tokens(left)), set(tokens(right))
    return len(first & second) / max(1, len(first | second))


class AlignmentFeatures:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(tokenizer=tokens, token_pattern=None, lowercase=False)
        self.bm25 = None

    def fit(self, rows, tickets):
        corpus = [issue_text(ticket) for ticket in tickets if ticket["split"] == "train"]
        corpus += [pr_text(row) for row in rows if row["split"] == "train"]
        if not corpus:
            raise ValueError("Training text is required for lexical features")
        self.vectorizer.fit(corpus)
        self.bm25 = BM25Okapi([tokens(text) or ["empty"] for text in corpus])
        return self

    def transform(self, rows, tickets):
        if self.bm25 is None:
            raise ValueError("Fit lexical statistics on training data first")
        lookup = {ticket["id"]: ticket for ticket in tickets}
        linked = [lookup[row["jira_id"]] for row in rows]
        jira_texts = [issue_text(ticket) for ticket in linked]
        pr_texts = [pr_text(row) for row in rows]
        jira_vectors = self.vectorizer.transform(jira_texts)
        pr_vectors = self.vectorizer.transform(pr_texts)
        tfidf = np.asarray(jira_vectors.multiply(pr_vectors).sum(axis=1)).ravel()
        # Keep the training IDF/average length, score each PR as its own document.
        scorer = copy.copy(self.bm25)
        document_tokens = [tokens(text) for text in pr_texts]
        scorer.doc_freqs = [Counter(document) for document in document_tokens]
        scorer.doc_len = [len(document) for document in document_tokens]
        scorer.corpus_size = len(rows)
        values = []
        for index, (row, ticket) in enumerate(zip(rows, linked)):
            values.append([
                tfidf[index], float(scorer.get_batch_scores(tokens(jira_texts[index]), [index])[0]),
                overlap(jira_texts[index], pr_texts[index]),
                float(ticket["module"] in tokens(pr_fields(row)[3])),
                overlap(ticket["module"], row["branch"]),
                float(not row["description"].strip()),
            ])
        values = np.array(values, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Alignment features must be finite")
        return values, list(FEATURE_NAMES)
