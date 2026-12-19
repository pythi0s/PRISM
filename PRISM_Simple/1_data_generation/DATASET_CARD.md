# PRISM Synthetic Benchmark: Dataset Card

## Purpose and provenance

All Jira tickets, PRs, authors, file paths, text and labels are generated locally by
`generate_data.py`. No organisation data and no generative LLM are used. The benchmark is for
studying how methods behave under controlled conditions. It is not a dataset of real defects.

## How it is built

- **Task catalogue:** 6 modules (auth, billing, database, email, search, storage) × 20
  operations = 120 tasks. Each operation has a Jira wording and a PR paraphrase.
- **Paraphrase variety:** independent Jira and PR title templates, three description renderings,
  and seeded synonym substitution (service, change, preserve, behavior, request, ...). The synonym
  list is small and finite, so this is controlled variety, not open-ended language.
- **Tickets:** one ticket per task, difficulty and split.

## Labels

- `is_aligned` and `misalignment_type`. About 65% of PRs start correctly linked (`none`). The rest
  are linked to the wrong ticket:
  - `partial`: same module, different task
  - `unrelated`: different module
  - `vague`: PR text is generic ("Maintenance")
- `is_high_risk`: drawn from a hidden logistic model of latent complexity, author familiarity and
  defect propensity, plus noise (Bernoulli draw).
- Changed files and the branch always describe the PR's actual task, not the wrongly linked ticket.

## Difficulty profiles

| | Partial share of negatives | Text-noise probability | Label-flip probability |
|---|---|---|---|
| Easy | 10% | 2% | 0% |
| Medium | 45% | 10% | 2% |
| Hard | 75% | 25% | 5% |

Text noise is an empty description, a typo, or an extra unrelated sentence. Alignment and risk
labels are flipped independently.

## Files

| File | Contents | Used by models? |
|---|---|---|
| `jira_tickets.csv` | Ticket text, module, date, split, difficulty, task group | Yes |
| `pull_requests.csv` | PR text fields, branch, file paths (JSON list), observable risk features, labels, split | Yes |
| `audit_hidden.csv` | Clean labels, latent variables, risk probability, correct ticket ID | **Never** |

Observable risk features: lines added and deleted, files changed, critical files, test files,
review comments, prior author PRs, and days since the author's previous PR. They are only noisy
proxies of the hidden variables. Author activity uses earlier PRs only.

## Splits and leakage controls

- Chronological split: train 60%, selection 10%, calibration 5%, threshold 5%, test 20%.
- Each task group belongs to exactly one split, across all difficulties.
- Every ticket is created before the PRs that link to it.
- Vocabulary and IDF are fitted on the training split only. Selection, calibration and threshold
  are reserved for model choice, calibration and threshold choice. Test is for the final evaluation.
- Ticket IDs are stripped from text before lexical scoring.

The generator runs 7 checks: unique IDs, ticket availability, task-group disjointness, time
order, file schema, no audit columns in the inputs, and both classes in every split. It also
prints a SHA-256 fingerprint, and the same seed gives the same fingerprint.

## Limits

The author controls the generator's assumptions. Shared templates, a finite task list, a simple
module-to-path mapping and non-empirical risk factors can inflate or distort scores. Very high
scores on this data should lead to harder held-out data, not to claims of real-world accuracy.
Validation on real data is future work.

## Reference documentation

- [Data-generation deep dive](./DATA_GENERATION_DEEP_DIVE.md): complete explanation of
  task construction, splits, mismatch types, hidden risk variables, validation and outputs.
- [Lexical-analysis deep dive](../2_lexical_analysis/LEXICAL_ANALYSIS_DEEP_DIVE.md):
  complete explanation of shared loading/tokenization, TF-IDF, BM25, structural features,
  leakage controls and the pilot ROC-AUC check.
