# PRISM Simple: Data Generation Deep Dive

This document explains the complete synthetic data-generation stage in
[`generate_data.py`](./generate_data.py). It is written for readers who want
to understand both the overall workflow and the exact behavior of each code
section.

## Purpose

The data-generation stage creates a benchmark with known answers:

- Which Jira ticket was actually linked to each pull request?
- Is that ticket correct or wrong?
- What kind of mismatch was made?
- Is the PR high risk according to hidden latent variables?

The data is synthetic. It is not a record of real defects or real organisation
activity. It is useful for controlled experiments, but its scores must not be
interpreted as estimates of real-world accuracy.

## Where the stage starts

The stage starts from [`run_all.sh`](../run_all.sh), which runs:

```bash
.venv/bin/python 1_data_generation/generate_data.py
```

or `python3` when no virtual environment exists.

The script can also be run directly:

```bash
cd PRISM_Simple
python3 1_data_generation/generate_data.py
```

Supported command-line options are:

```text
--seed NUMBER     Random seed; default 42
--records NUMBER  PRs per difficulty level; default 500
```

Example:

```bash
python3 1_data_generation/generate_data.py --seed 7 --records 500
```

The seed controls every random choice in the benchmark. The data is therefore
reproducible as long as the script and seed stay the same.

## Main execution flow

The top-level `main()` function performs these operations:

1. Parses `--seed` and `--records`.
2. Calls `generate(...)`.
3. Calls `check(...)`.
4. Creates `PRISM_Simple/data/`.
5. Writes three CSV files.
6. Calculates a SHA-256 fingerprint over those files.
7. Prints benchmark summaries and an example mismatch.

The generated files are:

| File | Contents | Model-visible? |
|---|---|---|
| `data/jira_tickets.csv` | Jira ticket text and metadata | Yes |
| `data/pull_requests.csv` | PR text, observable features, noisy labels, split and difficulty | Yes |
| `data/audit_hidden.csv` | Clean labels, correct ticket IDs and latent risk variables | No |

The output directory is calculated relative to the script:

```text
PRISM_Simple/1_data_generation/generate_data.py
PRISM_Simple/data/
```

This means the script does not depend on the user's current terminal directory.

## Benchmark structure

### Modules

The module catalogue contains:

- `auth`
- `database`
- `email`
- `search`
- `billing`
- `storage`

There are six modules.

### Operations

The script contains 20 operation pairs. Each pair has:

1. A Jira-style phrase.
2. A paraphrased PR-style phrase.

For example:

```text
Jira: refresh expired credentials
PR:   renew stale access tokens
```

The two phrases mean approximately the same thing but do not use identical
wording.

Combining modules and operations creates:

```text
6 modules × 20 operations = 120 tasks
```

A task is identified internally by:

```text
module + ":" + operation
```

For example:

```text
auth:validate incoming requests
```

This `group_id` is used as the basic leakage-control unit.

## Chronological splits

The split order is:

```text
train -> selection -> calibration -> threshold -> test
```

The configured shares are:

| Split | Fraction |
|---|---:|
| `train` | 60% |
| `selection` | 10% |
| `calibration` | 5% |
| `threshold` | 5% |
| `test` | 20% |

The number of tasks assigned to each split is:

| Split | Tasks |
|---|---:|
| `train` | 72 |
| `selection` | 12 |
| `calibration` | 6 |
| `threshold` | 6 |
| `test` | 24 |

Each task is placed in exactly one split. That means all tickets and PRs with
the same task group stay together.

The `tasks_per_split` counts are 120 tasks in total:

```text
72 + 12 + 6 + 6 + 24 = 120
```

The intended shares are repeated in `SPLIT_FRACTIONS`, although the actual PR
count for the test split is calculated after rounding earlier splits.

Each split occupies a later 40-day period:

```text
train       2026-01-01
selection   2026-02-10
calibration 2026-03-22
threshold   2026-05-01
test        2026-06-10
```

This is a simulated time timeline. It makes train/selection/calibration/
threshold/test behave like chronological stages.

## Difficulty profiles

Every split and task is generated for all three difficulty levels:

| Difficulty | Partial mismatch share | Text-noise probability | Label-flip probability |
|---|---:|---:|---:|
| Easy | 10% | 2% | 0% |
| Medium | 45% | 10% | 2% |
| Hard | 75% | 25% | 5% |

The definitions are:

- **Partial mismatch share:** among all mismatches, what fraction has another
  task from the same module?
- **Text noise:** probability that a PR description is empty, misspelled or
  polluted with an unrelated sentence.
- **Label noise:** probability that a reported alignment or risk label is
  flipped independently.

Difficulty settings are applied before PR creation. A PR's difficulty is stored
in both the ticket and PR rows.

## Step 1: Shuffle and split the tasks

`generate(seed, records_per_difficulty)` begins by creating a fixed random
generator:

```python
rng = random.Random(seed)
```

It creates the task list:

```python
all_tasks = [
    (module, jira_operation, pr_paraphrase)
    for module in MODULES
    for jira_operation, pr_paraphrase in OPERATIONS
]
```

It shuffles that list.

Then it assigns task slices to splits:

```text
first 72 tasks   -> train
next 12 tasks    -> selection
next 6 tasks     -> calibration
next 6 tasks     -> threshold
last 24 tasks    -> test
```

Each task belongs to a single split. The script later asserts this as one of
its seven checks.

## Step 2: Generate Jira tickets

For each split and difficulty, the script loops through that split's tasks.

One Jira ticket is created for every task/difficulty/split combination.

Each ticket contains:

- `id`
- `title`
- `description`
- `module`
- `created_date`
- `split`
- `difficulty`
- `group_id`

### Ticket ID

Ticket IDs follow this pattern:

```text
PROJ-<seed>-<split>-<difficulty>-<task_index>
```

For example:

```text
PROJ-42-train-easy-0
```

The ID encodes enough metadata to distinguish tickets without using a random
database identifier.

### Ticket text templates

Title choices include:

- `<module>: <Jira operation>`
- `<Jira operation> in <module>`
- `Request: <PR paraphrase> for <module>`

Description choices include templates such as:

- “The module service must perform the Jira operation.”
- “Please perform the PR paraphrase in the module.”
- “Users need the module component to perform the Jira operation.”

The final text is passed through `swap_synonyms()`, which randomly replaces
selected words with allowed synonyms.

Example synonym families include:

```text
service     -> service, component, subsystem
change      -> change, update, modification
preserve    -> preserve, retain, maintain
existing    -> existing, current, previous
behavior    -> behavior, functionality, operation
request     -> request, call, operation
```

Capitalization is preserved. If the matched word is title-case, the replacement
is also title-cased.

### Ticket availability

The ticket for a split is created before PR generation for that same split.
Tickets are timestamped at the beginning of their split window.

Before a PR is saved, the validation layer confirms that:

- The linked ticket exists.
- The correct ticket exists for non-vague PRs.
- The ticket is in the PR's split.
- The ticket has the PR's difficulty.
- The ticket was created before the PR.

## Step 3: Choose a task and a correct ticket

Each PR first chooses a task randomly from its split.

The task belongs to:

- One module.
- One Jira operation.
- One PR paraphrase.

The correct ticket is found from:

```python
ticket_id_for_task[(module, operation)]
```

Initially:

```text
linked_ticket = correct_ticket
mismatch = "none"
```

## Step 4: Decide whether the link is wrong

A PR gets a mismatch with probability `MISMATCH_RATE`, currently `0.35`.

This means approximately:

- 65% initially have correct links.
- 35% get partial, unrelated or vague treatment.

If a mismatch occurs, the script first draws a random number.

### Partial mismatch

If the random value is below the difficulty's `partial` share, the script
chooses a different task in the same module.

Example:

```text
Actual task: auth:validate incoming requests
Linked task: auth:cancel pending operations
```

This is designed to be difficult because both tasks share the `auth` module
and may share common wording.

### Unrelated mismatch

If the random value is at least the partial threshold but below `0.90`, the
script chooses a task from a different module.

Example:

```text
Actual task: auth:validate incoming requests
Linked task: billing:export historical activity
```

This is generally easier to detect because module names and file paths differ.

### Vague mismatch

The remaining 10% becomes a vague mismatch when candidates are available.
The PR text is replaced entirely with:

```text
title:         Maintenance
description:   Minor cleanup
code summary:  Refactor helpers
```

The script has no useful task-specific text for these PRs.

For a vague mismatch:

- `misalignment_type` is `vague`.
- The PR is not aligned.
- `correct_jira_id` is stored as an empty string in `audit_hidden.csv`.

## Step 5: Generate PR text

The PR title is selected from templates based on the actual task:

- `module: PR paraphrase`
- `PR paraphrase for module`
- `module change: Jira operation`

The description is selected from templates based on the actual task:

- “Updated module to PR paraphrase. Existing interfaces remain compatible.”
- “This change will PR paraphrase in module; callers keep the same contract.”
- “For module, we now PR paraphrase. Added coverage for new behavior.”

Both title and description receive synonym substitution.

The code summary is generated directly:

```text
Adjust <module> handlers to <PR paraphrase>
```

The branch is always:

```text
change/<actual-module>
```

The changed-file paths are based on the actual module:

```text
src/<actual-module>/handler_0.py
src/<actual-module>/handler_1.py
...
tests/test_<actual-module>.py
```

The module and file paths remain about the real task even if the linked ticket
is wrong. This is important: PR text and files describe the actual PR, while
`jira_id` may point to a wrong ticket.

## Step 6: Add PR text noise

At a probability determined by difficulty, the PR description is changed.

Possible noise is:

1. Empty string.
2. Replace `service` with `servce`.
3. Append “Also updated unrelated documentation.”

This is done independently of mismatch and risk labels.

## Step 7: Create hidden risk variables

The script creates three latent variables:

### Latent complexity

```text
mean: 0
standard deviation: 1
```

Higher complexity implies larger, more extensive changes.

### Latent author familiarity

```text
mean: 0
standard deviation: 1
```

Higher familiarity means the author is more familiar with the code.

### Latent defect propensity

```text
mean: 0
standard deviation: 1
```

This represents unknown or unobserved factors that increase defect risk.

The three variables are never written to `pull_requests.csv`.

## Step 8: Calculate hidden risk probability

The latent risk score is:

```text
score =
    -1
    + 1.2 × complexity
    - 0.7 × familiarity
    + 0.8 × propensity
    + Gaussian random noise with standard deviation 0.4
```

The score is converted to a probability using a sigmoid:

```text
probability = 1 / (1 + exp(-score))
```

The result is always between 0 and 1.

The final true risk label is sampled:

```text
truly_high_risk = 1
if a random value is less than the probability
otherwise 0
```

The risk probability and latent variables are stored only in
`audit_hidden.csv`.

## Step 9: Generate visible PR features

The visible features are noisy consequences of the hidden variables.

### Changed code files

The number of source files is:

```text
round(3 + complexity + Gaussian(0, 1))
```

It is restricted to 1–10.

For example:

```text
n_code_files = 1 to 10
```

Sixty-five percent of PRs may additionally receive:

```text
tests/test_<module>.py
```

This is stored as a JSON list in `files_changed`.

### Lines added

```text
max(1, round(80 + 35 × complexity + Gaussian(0, 30)))
```

This feature increases with hidden complexity but has substantial noise.

### Lines deleted

```text
max(0, round(30 + 15 × complexity + Gaussian(0, 15)))
```

This feature also increases with complexity.

### Review comments

```text
max(0, round(4 - familiarity + Gaussian(0, 2)))
```

An author with higher hidden familiarity tends to receive fewer comments.

### Aggregate file counts

The PR stores:

- `files_count`
- `critical_file_count`
- `test_files_count`

Critical files are defined as paths containing `/auth/` or `/database/`.

At present, test files are counted only if the path starts with `tests/`.

## Step 10: Generate author history

There are 12 authors:

```text
author-0 ... author-11
```

The script chooses one author randomly for each PR.

It keeps a list of previous PR creation dates for every author.

When a PR is processed, it calculates:

```text
earlier_prs = previous PR dates earlier than this PR
```

Only earlier PRs are counted:

- `prior_author_prs` is the count of earlier PRs.
- `days_since_author_pr` is the number of days since the latest earlier PR.
- If no earlier PR exists, the fallback is 30 days.

This is a “time-safe” feature: the script does not allow future author activity
to contribute to an earlier PR.

## Step 11: Create PR timestamps

Every PR is placed inside its split window.

The timestamp is:

```text
split_start + 1 day + i × (25 / PR count) days
```

This produces a smooth sequence inside each split.

The split start is a 40-day window's beginning.

The dataset uses one value for `i` within a split/difficulty generation loop.
PR timestamps are based on the PR position within that loop, not a task's
global position.

## Step 12: Create alignment and risk labels

The clean alignment label is:

```text
truly_aligned = 1 if mismatch == "none"
truly_aligned = 0 otherwise
```

The clean risk label is the hidden Bernoulli sample described above.

The script may then flip each label independently using the difficulty's
`label_noise` probability.

The reported labels are:

```text
is_aligned = truly_aligned XOR random_flip
is_high_risk = truly_high_risk XOR random_flip
```

The two labels are flipped using separate random decisions.

### Important result

There are therefore two sources of truth:

| Column | Meaning |
|---|---|
| `is_aligned` | Reported/noisy label for experiments |
| `clean_is_aligned` | True label before label noise |
| `is_high_risk` | Reported/noisy risk label |
| `clean_is_high_risk` | True risk label before label noise |

Only `pull_requests.csv` is used by normal model scripts.

## Complete pull-request row

A visible PR row contains:

- `pr_id`
- `jira_id`
- `title`
- `description`
- `code_change_summary`
- `branch`
- `files_changed`
- `created_date`
- `author`
- `lines_added`
- `lines_deleted`
- `files_count`
- `critical_file_count`
- `test_files_count`
- `comment_count`
- `prior_author_prs`
- `days_since_author_pr`
- `is_aligned`
- `is_high_risk`
- `misalignment_type`
- `split`
- `difficulty`
- `group_id`

The actual and visible data is stored in `pull_requests.csv`.

## Complete hidden row

An audit row contains:

- `pr_id`
- `correct_jira_id`
- `clean_is_aligned`
- `clean_is_high_risk`
- `latent_complexity`
- `latent_familiarity`
- `latent_propensity`
- `risk_probability`

Vague mismatches have an empty `correct_jira_id` because no correct ticket link
can be represented by the original “wrong task” choice.

## PR count calculation

The script loops over splits and difficulties.

For each split except test:

```python
pr_count = round(records_per_difficulty * split_fraction)
```

For the test split:

```python
pr_count =
    records_per_difficulty
    - sum(round(records_per_difficulty * fraction)
          for all fractions before test)
```

This makes the test split absorb rounding differences.

With the default `500` and standard fractions:

| Split | Records per difficulty |
|---|---:|
| Train | 300 |
| Selection | 50 |
| Calibration | 25 |
| Threshold | 25 |
| Test | 100 |

Across three difficulties:

```text
500 × 3 = 1,500 PRs
```

## Seven validation checks

The `check(tickets, prs, hidden)` function is a central integrity gate.

### 1. ID uniqueness

It asserts:

- Ticket IDs are unique.
- PR IDs are unique.

### 2. Ticket existence and availability

For each PR and audit row, it checks every ticket ID in the set:

- PR's linked ticket
- Correct ticket

Vague PRs have no correct ticket, so an empty ID is excluded.

It verifies:

- Ticket exists.
- Ticket split equals PR split.
- Ticket difficulty equals PR difficulty.
- Ticket creation date is earlier than or equal to the PR date.

### 3. Task group split disjointness

For every ticket and PR, it reads `group_id`.

It requires the task to stay in exactly one split.

This is the key task-level leakage control.

### 4. Split time ordering

For adjacent split pairs, it compares the maximum timestamp in the earlier split
with the minimum timestamp in the later split.

It requires:

```text
latest earlier PR < earliest later PR
```

This prevents split overlap.

### 5. File schema

For every PR, `json.loads(files_changed)` must produce:

- A Python list.
- Only string elements.

### 6. Hidden-column separation

The script calculates all columns in `hidden[0]` except `pr_id`.

It asserts that none of those columns appear in the first PR row.

This verifies that the hidden variables do not leak into `pull_requests.csv`.

### 7. Both label classes in every split

For each split and both reported labels:

- `is_aligned`
- `is_high_risk`

The script verifies that both 0 and 1 appear.

This prevents a split from accidentally having only one label class.

## CSV writing

`save_csv(path, rows)`:

1. Opens the file in write mode.
2. Uses `csv.DictWriter`.
3. Uses column names from the first row.
4. Writes the header.
5. Writes all records.

The script assumes each row has the same keys.

The file order is deterministic under the fixed seed.

## SHA-256 fingerprint

After saving:

1. Create a SHA-256 object.
2. Read the three CSV files.
3. Add their raw bytes to the fingerprint.

This fingerprint proves only byte-level reproducibility. It does not verify the
validity of the data, because the seven checks perform that work.

The same seed and script produce the same CSV bytes and fingerprint.

## Summary output

The script prints:

- Ticket count.
- PR count.
- Output directory.
- SHA-256 fingerprint.
- PR and label counts by difficulty.
- Misalignment-type counts.
- PR counts by split.
- A sample partial mismatch containing both the ticket and PR text.

## Example end-to-end trace

Consider one easy training PR:

1. Randomly select task:

```text
auth:validate incoming requests
```

2. Find the correct ticket:

```text
PROJ-42-train-easy-12
```

3. Randomly decide there is a mismatch.
4. Randomly classify it as a partial mismatch.
5. Select another auth task:

```text
auth:cancel pending operations
```

6. Set `jira_id` to that ticket.
7. Leave the PR text and files about incoming request validation.
8. Set `misalignment_type` to `partial`.
9. Set `is_aligned` to 0.
10. Generate separate hidden risk variables.
11. Generate visible risk features.
12. Save a PR row and hidden audit row.

This is why partial mismatches are harder: the wrong ticket and PR may share
the module and some wording.

## Main limitations

The generator is intentionally simple.

Its main limitations are:

- The task catalogue is finite.
- Phrase templates are reused.
- Synonym variation is limited.
- Module-to-path mapping is direct.
- Hidden risk variables are generated from a deliberately simple formula.
- Text noise is applied in only three ways.
- Label noise is independent rather than semantically realistic.
- Results may be inflated by the controlled assumptions.

The dataset is therefore appropriate for measuring method behavior under
controlled conditions, not for claiming production defect prediction accuracy.

## Recommended reading order

For a complete understanding:

1. Read `MODULES`, `OPERATIONS`, `DIFFICULTIES` and `SPLIT_FRACTIONS`.
2. Follow `generate(...)`.
3. Follow the PR mismatch branch.
4. Follow the hidden-risk branch.
5. Follow `check(...)`.
6. Follow `save_csv(...)`.
7. Inspect generated CSV rows.
8. Read the lexical feature stage.
