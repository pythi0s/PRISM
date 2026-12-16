# PRISM: Mid-Semester Demo

**PRISM: Pull Request Intelligence for Semantic Mapping**
Bhagyashri Kiran Bhat · 2022wc15160 · MTech ISS (WASE) · Wipro Technologies, Pune

This folder contains the work completed by the mid-semester review, in a form that can be
run live in front of the examiner:

| Report section | What is demonstrated here |
|---|---|
| 5.2 Phase 2: synthetic benchmark (completed) | Seeded generator, validator, SHA-256 fingerprint, audit separation, dataset card |
| 5.3 Phase 3: lexical and structural features (completed part) | TF-IDF cosine, BM25, identifier overlap, module-to-path match, branch overlap, missing-description flag |
| 5.3 Engineering | Staged CLI, resumable `run_state.json`, single-thread CPU limits, unit tests |
| 6 Preliminary observations | Pilot check: TF-IDF cosine on 300 training PRs (slides 10–11) |

Everything runs **offline on the CPU** in a few seconds. No GPU, no model downloads, no internet
(after the one-time setup).

Not included, because these phases are still in progress or not started: the bge-base-en-v1.5
bi-encoder, the cross-encoder, fine-tuning, the calibrated classifier and the risk model.

---

## How to run (two commands)

```bash
cd PRISM_Mid_Term
./setup.sh        # one time only (needs internet): creates .venv and installs 4 packages
./run_demo.sh     # guided demo: press Enter to move to the next step
```

Use `./run_demo.sh --auto` to run all steps without pausing.

> **Before the review:** run `./setup.sh` and `./run_demo.sh --auto` once on the presentation
> laptop. After that, no internet is needed. `expected_output/demo_transcript.txt` holds a full
> recorded run you can fall back on.

Requirements: Linux or macOS (or WSL) with Python 3.10 or newer. On Ubuntu, if `setup.sh`
reports that it cannot create a venv, run `sudo apt install python3-venv` first.

---

## What each demo step shows, and what to say

| Step | Command run | What to say |
|---|---|---|
| 1. Reproducibility | `prism reproduce` | "The same seed and configuration produce an identical benchmark. Both runs give the same SHA-256 fingerprint; a different seed gives a different one." |
| 2. Generate + validate | `prism run-all --stop-after validate` | "Stage 1 generates 1,500 PRs (500 per difficulty) split chronologically 60/10/5/5/20. Stage 2 runs the validator: identifiers, chronology, task-group disjointness, file schema, no audit columns in inputs, both classes per partition. I deliberately interrupt the run here." |
| 3. Run state | `prism status` | "`run_state.json` records which stages finished, so an interrupted run can continue." |
| 4. Inside the benchmark | `prism inspect` | "Three difficulty profiles with 10/45/75% partial negatives. Here is one aligned, partial, unrelated and vague example. On the risk side, the model sees only the observable features; the latent complexity, familiarity, propensity and the risk probability stay in the audit file." |
| 5. Tamper detection | `prism validate --tamper-demo` | "If even one character of the data changes, the fingerprint no longer matches and loading fails." |
| 6. Resume: features + pilot | `prism run-all --resume` | "Resuming skips generation and validation. Stage 3 computes the six lexical/structural features with vocabulary and IDF fitted on training data only. Stage 4 is the pilot: TF-IDF cosine alone gives a ROC-AUC of 0.926 on easy but 0.763 on hard, and partial negatives (0.135) sit between correct pairs (0.449) and unrelated ones (0.046). This is the gap the semantic encoders will target." |
| 7. Unit tests | `pytest -v tests` | "Sixteen tests cover seed reproducibility, paraphrase variation, chronology, task-group disjointness, schemas, hidden-variable exclusion, train-only vocabulary, the pilot sample and resume." |
| 8. Outputs | | Shows the generated files and the pilot tables. |

---

## Running individual commands

Prefix every command with `.venv/bin/python -m prism` (or activate the venv with
`source .venv/bin/activate` and use `python -m prism`).

| Command | Purpose |
|---|---|
| `generate --output DIR [--records 500] [--seed 42]` | Stage 1: generate the benchmark |
| `validate --output DIR [--tamper-demo]` | Stage 2: run all validator checks and verify the SHA-256 fingerprint |
| `features --output DIR` | Stage 3: lexical and structural features → `features.csv` |
| `pilot --output DIR` | Stage 4: pilot check → `pilot_results.json`, `pilot_results.md` |
| `inspect --output DIR` | Difficulty profiles, examples, hidden risk vs audit |
| `reproduce [--records 500] [--seed 42]` | Same seed → same fingerprint |
| `run-all --output DIR [--resume] [--stop-after STAGE]` | All stages with a resumable run state |
| `status --output DIR` | Show `run_state.json` |

---

## Folder contents

```
PRISM_Mid_Term/
├── README.md                 this file
├── DATASET_CARD.md           how the benchmark is built, labels, splits, limits
├── setup.sh                  one-time environment setup
├── run_demo.sh               guided demo
├── requirements.txt          numpy, scikit-learn, rank-bm25, pytest (pinned)
├── prism/
│   ├── data.py               generator + validator (Phase 2)
│   ├── features.py           lexical + structural features (Phase 3)
│   ├── pilot.py              pilot check (Chapter 6)
│   └── cli.py                staged command-line interface + run state
├── tests/                    16 unit tests
└── expected_output/          recorded demo run and pilot results (fallback)
```

### Files produced in `demo_run/`

| File | Contents |
|---|---|
| `pull_requests.csv` | 1,500 PRs: text fields, branch, file paths, observable risk features, labels, difficulty, misalignment type, split |
| `jira_tickets.csv` | 360 Jira tickets (one per task, difficulty and partition) |
| `audit.json` | Clean labels, latent variables and risk probabilities. **Never read by models.** |
| `splits.json` | PR IDs in each partition |
| `dataset.json` | Generation config, SHA-256 fingerprint, split counts, realised misalignment counts |
| `features.csv` | Six lexical/structural features per PR |
| `feature_summary.json` | Mean feature value by misalignment type; vocabulary size |
| `pilot_results.json` / `.md` | Pilot tables 4 and 5 |
| `run_state.json` | Completed stages and status |

---

## Pilot settings (for questions)

- Benchmark: seed 42, 500 PRs per difficulty (1,500 in total).
- Sample: the first 100 training-partition PRs (chronologically) of each difficulty, so 300 PRs.
- Feature: TF-IDF cosine between the Jira text (title + description) and the PR text fields
  (title + description + code-change summary). File paths are excluded from the pilot because
  the module-to-path feature covers them separately.
- Vocabulary and IDF are fitted on the training partition. No model is trained, and the
  selection, calibration, threshold and test partitions are not used.

### Expected pilot results

| Difficulty | PRs | Aligned / misaligned | High-risk share | ROC-AUC |
|---|---|---|---|---|
| Easy | 100 | 61 / 39 | 30% | 0.926 |
| Medium | 100 | 59 / 41 | 46% | 0.901 |
| Hard | 100 | 62 / 38 | 36% | 0.763 |
| All | 300 | 182 / 118 | 37% | 0.860 |

| Misalignment type | PRs | Mean cosine |
|---|---|---|
| None (correctly linked) | 189 | 0.449 |
| Partially related | 44 | 0.135 |
| Unrelated | 59 | 0.046 |
| Vague | 8 | 0.000 |

189 PRs were generated as correctly linked, but 182 carry the aligned label. The difference
comes from the label-flip noise.
