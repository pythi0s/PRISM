# PRISM: Simple Scripts (Mid-Semester Work)

This is a plain-script version of the mid-semester work: one script per step, no package
and no CLI. It produces the **same numbers** as `../PRISM_Mid_Term` (seed 42) and the
mid-semester slides.

## Scope: only work reported as completed at mid-semester

| Mid-semester status | Item | Here? |
|---|---|---|
| Completed (Phase 2) | Seeded synthetic benchmark, validator, SHA-256 fingerprint, dataset card | ✅ `1_data_generation/` |
| Completed (Phase 3 part) | TF-IDF cosine, BM25, identifier overlap, module-to-path, branch overlap, missing-description (train-only IDF, ticket IDs excluded) | ✅ `2_lexical_analysis/lexical_features.py` |
| Preliminary observations | Pilot: TF-IDF cosine on 300 training PRs | ✅ `2_lexical_analysis/pilot_tfidf_check.py` |
| Completed (engineering) | Staged CLI, resumable run-state, unit tests | ❌ kept out for simplicity (see `../PRISM_Mid_Term`) |
| In progress | bge-base-en-v1.5 bi-encoder, cross-encoder re-scoring | ❌ not included |
| Not started | Fine-tuning, calibrated classifier, risk model, SHAP | ❌ not included |

```
PRISM_Simple/
├── 1_data_generation/
│   ├── generate_data.py        builds the synthetic Jira tickets + PRs, runs 7 checks
│   ├── DATASET_CARD.md         how the benchmark is built, labels, splits, limits
│   └── DATA_GENERATION_DEEP_DIVE.md
│                              complete data-generation walkthrough
├── 2_lexical_analysis/
│   ├── common.py               shared helpers (load data, tokenize, build texts)
│   ├── lexical_features.py     six lexical/structural features per PR
│   ├── pilot_tfidf_check.py    pilot: TF-IDF cosine → ROC-AUC per difficulty
│   └── LEXICAL_ANALYSIS_DEEP_DIVE.md
│                              complete lexical-analysis walkthrough
├── run_all.sh                  runs all three scripts in order
├── data/                       (created) jira_tickets.csv, pull_requests.csv, audit_hidden.csv
└── results/                    (created) features.csv, pilot_results.txt
```

## Setup (one time)

```bash
cd PRISM_Simple
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt     # numpy + scikit-learn only
```

## Run

```bash
./run_all.sh
```

or one step at a time:

```bash
.venv/bin/python 1_data_generation/generate_data.py          # --seed 7 --records 500 optional
.venv/bin/python 2_lexical_analysis/lexical_features.py
.venv/bin/python 2_lexical_analysis/pilot_tfidf_check.py
```

Everything runs offline on a CPU in a few seconds.

---

## Step 1: Synthetic data (`generate_data.py`)

**Why synthetic?** Real PR–Jira data has no reliable labels for "this link is wrong". When we
generate the data ourselves, we know the right answer for every PR.

**How it works**

1. 6 modules × 20 operations = 120 *tasks*. Each operation has a Jira wording
   ("refresh expired credentials") and a PR wording that means the same thing
   ("renew stale access tokens").
2. Tasks are split by time into train / selection / calibration / threshold / test
   (60 / 10 / 5 / 5 / 20 %), and each task appears in only one split, so there is no leakage.
3. Each task gets one Jira ticket per difficulty level.
4. Each PR picks a task. About 35% of PRs are then linked to the **wrong** ticket:
   - `partial`: a different task in the *same* module (hard to spot)
   - `unrelated`: a ticket from a *different* module (easy to spot)
   - `vague`: the PR text is just "Maintenance / Minor cleanup"
5. Three difficulty levels change how hard the data is:

   | | partial share of mismatches | text noise | label noise |
   |---|---|---|---|
   | easy | 10% | 2% | 0% |
   | medium | 45% | 10% | 2% |
   | hard | 75% | 25% | 5% |

6. **Hidden risk.** Three secret values (complexity, author familiarity, propensity) set the
   probability that a PR is high risk. Only their visible effects (lines added, files, comments,
   the author's earlier PRs) go into `pull_requests.csv`. The secret values go into
   `audit_hidden.csv`, which models never read.
7. Seven sanity checks run automatically: unique IDs, ticket availability, task groups in one
   split, time order, file schema, no hidden columns, and both classes in every split. A SHA-256
   fingerprint is printed, and the same seed always gives the same fingerprint.

## Step 2a: Lexical features (`lexical_features.py`)

Each PR is compared with its linked Jira ticket:

| Feature | Meaning |
|---|---|
| `tfidf_cosine` | Word similarity in which rare words count more (0–1) |
| `bm25` | Search-engine relevance score of the PR for the ticket text |
| `identifier_overlap` | Jaccard overlap: words in both texts ÷ words in either |
| `module_path_match` | 1 if the ticket's module appears in the changed file paths |
| `branch_overlap` | Word overlap between the ticket's module and the branch name |
| `missing_description` | 1 if the PR description is empty |

Word statistics (vocabulary, IDF, average length) are learned from the **training split only**,
and ticket IDs are stripped from the text so that a match can't come from a shared ID.
BM25 is written out by hand in the script, so each part of the formula can be explained.

## Step 2b: Pilot check (`pilot_tfidf_check.py`)

The pilot uses the first 100 training PRs of each difficulty (300 in total). Each one gets a
single score, the TF-IDF cosine, and we measure how well that score separates aligned from
misaligned links. No model is trained.

| Difficulty | PRs | Aligned / misaligned | High-risk share | ROC-AUC |
|---|---|---|---|---|
| Easy | 100 | 61 / 39 | 30% | 0.926 |
| Medium | 100 | 59 / 41 | 46% | 0.901 |
| Hard | 100 | 62 / 38 | 36% | 0.763 |
| All | 300 | 182 / 118 | 37% | 0.860 |

| Misalignment type | PRs | Mean cosine |
|---|---|---|
| none (correct) | 189 | 0.449 |
| partial | 44 | 0.135 |
| unrelated | 59 | 0.046 |
| vague | 8 | 0.000 |

**Takeaway:** word matching works well on easy data but drops on hard data. Partial mismatches
share vocabulary with the correct ticket, and the bi-encoder and cross-encoder (in progress, not
part of this folder) target exactly that gap.
