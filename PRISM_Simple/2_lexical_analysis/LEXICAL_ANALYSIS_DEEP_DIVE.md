# PRISM Simple: Lexical Analysis Deep Dive

This document explains every stage in the PRISM Simple lexical-analysis folder:

- [`common.py`](./common.py)
- [`lexical_features.py`](./lexical_features.py)
- [`pilot_tfidf_check.py`](./pilot_tfidf_check.py)

It also explains the purpose of each feature, the formulas used, the leakage
controls and the interpretation of the generated outputs.

## Stage purpose

Lexical analysis asks:

> When a PR is linked to a Jira ticket, do their text and structural fields
> look as if they describe the same work?

This stage does not train an alignment model.

It produces:

- Six numerical features for every PR-Jira pair.
- A simple TF-IDF cosine pilot.
- ROC-AUC values for easy, medium and hard data.

The scripts run after data generation and read only the model-visible CSV files.
They do not read `audit_hidden.csv`.

## Execution order

`run_all.sh` executes:

```text
lexical_features.py
pilot_tfidf_check.py
```

No script executes the other directly. Both depend on `common.py`.

The expected final outputs are:

| File | Created by |
|---|---|
| `results/features.csv` | `lexical_features.py` |
| `results/pilot_results.txt` | `pilot_tfidf_check.py` |

## Shared helper module: `common.py`

[`common.py`](./common.py) centralizes loading and text preparation.

## Loading data

`load_data()` expects these files:

```text
data/pull_requests.csv
data/jira_tickets.csv
```

If `pull_requests.csv` is missing, it raises:

```text
No data found. Run 1_data_generation/generate_data.py first.
```

This script therefore requires the data-generation stage to run first.

The PR file is loaded as a list of dictionaries.

The Jira file is loaded as a dictionary:

```text
jira_id -> Jira row
```

That makes linked-ticket lookup fast and direct:

```python
ticket = tickets[pr["jira_id"]]
```

CSV values are strings by default. `load_data()` converts:

```text
is_aligned   -> integer
is_high_risk -> integer
files_changed JSON -> space-separated file-path text
```

The last conversion does not modify the original file. It creates a derived
`pr["files"]` string for the lexical tokenizer.

## Ticket text

`jira_text(ticket)` combines:

```text
ticket title + ". " + ticket description
```

For example:

```text
billing: export historical activity.
Please download past event records in billing...
```

## PR text

`pr_text(pr, include_files=True)` combines:

```text
title
description
code_change_summary
```

When `include_files=True`, it adds the space-separated file paths.

The result has fields separated by `. `:

```text
PR title. PR description. code summary. file paths
```

The feature script uses file paths.

The pilot script excludes file paths because the pilot is testing language
matching only. The structural module-to-path feature is measured separately.

## Tokenization

`tokenize(text)` performs these steps:

1. Removes ticket or PR IDs using:

```text
PROJ-<characters>
PR-<characters>
```

2. Converts text to lowercase.
3. Extracts one or more consecutive ASCII letters.

For example:

```text
src/auth/handler_0.py
```

becomes:

```text
["src", "auth", "handler", "py"]
```

The expression `re.findall(r"[a-z]+", text.lower())` means punctuation,
digits and underscores become boundaries.

### Why IDs are removed

Ticket IDs such as `PROJ-42-train-easy-3` or PR IDs such as `PR-42-1` contain
seed, split and sequence information.

Without ID removal, the scripts could use those IDs as evidence even though they
are administrative identifiers, not semantic task text.

For example, PR and ticket IDs could share `42` or the same training split and
accidentally inflate similarity.

The removal step ensures each score comes only from text that a human could
use to understand the work:

- Titles
- Descriptions
- Code summaries
- File paths

## Leakage control

Both lexical scripts learn vocabulary and IDF statistics from training rows only.

They never fit word statistics on:

- Selection
- Calibration
- Threshold
- Test

This prevents the script from learning what words exist in later splits.

Ticket IDs are removed during tokenization before fitting.

## Lexical feature script

[`lexical_features.py`](./lexical_features.py) computes six features for every
PR-Jira pair.

It does not alter `pull_requests.csv`.

Its only final output is `results/features.csv`, plus printed summaries.

## Training vocabulary

Before computing features, the script combines:

1. Every Jira title and description in the training split.
2. Every training PR title, description, code summary and file text.

These become the training documents:

```text
training ticket texts
+ training PR texts
```

The union is used for:

- TF-IDF vocabulary
- TF-IDF document frequency
- BM25 document frequency
- BM25 average document length

The number of ticket and PR texts is printed:

```text
Learned a vocabulary of X words from Y training texts.
```

## TF-IDF vocabulary fitting

The script uses scikit-learn:

```python
TfidfVectorizer(
    tokenizer=tokenize,
    token_pattern=None,
    lowercase=False
)
```

Why `lowercase=False`?

`tokenize()` already lowers text. Calling scikit-learn lowercase again would
be redundant.

Why `token_pattern=None`?

The custom tokenizer does the split instead of scikit-learn's default regex.

### TF-IDF formula

For a term `t` in a document `d`:

```text
TF-IDF(t,d) = TF(t,d) × IDF(t)
```

In this implementation, scikit-learn controls the exact normalization and IDF
variant. The important behavior is:

- Repeated terms receive weight.
- Very rare terms receive more weight.
- Very common terms receive less weight.
- The vectors are normalized by the vectorizer.

The exact scoring script uses two transformed vectors:

```text
jira_vector
pr_vector
```

## TF-IDF cosine feature

Cosine similarity compares two vectors:

```text
cosine(a,b) = dot(a,b) / (length(a) × length(b))
```

Because scikit-learn TF-IDF vectors are normalized to unit length:

```text
cosine(a,b) = dot(a,b)
```

The script computes:

```python
j_vec.multiply(p_vec).sum()
```

That is a sparse-vector element-wise multiplication followed by summation.

Range:

```text
0.0 = no cosine alignment
1.0 = maximum cosine alignment
```

Values can be viewed as language similarity, not probability.

### Interpretation

High cosine:

- Jira and PR use similar distinctive words.

Low cosine:

- Jira and PR use different words.
- The linked ticket may be wrong.
- The PR may be vague or noisy.

Cosine is sensitive to vocabulary overlap but cannot prove semantic agreement.

## BM25 feature

BM25 is implemented manually in `BM25` rather than by an external library.

This is intentionally done so each part can be explained.

## BM25 training

The constructor receives the training documents.

It:

1. Tokenizes every training document.
2. Counts average document length.
3. Counts document frequency for every term.

Document frequency means:

```text
number of training documents containing term w
```

A term that appears multiple times in one document counts once for that
document's frequency.

Average length is:

```text
total training-document word counts / number of documents
```

## BM25 IDF

The script computes:

```text
IDF(w) =
    log(N - n + 0.5) - log(n + 0.5)
```

where:

- `N` = number of training documents.
- `n` = number of documents containing `w`.

For very common words, this can become negative.

The script applies a positive floor:

```text
floor = epsilon × average positive-IDF-family value
epsilon = 0.25
```

It replaces every negative IDF with this floor.

This is the standard BM25Okapi-style behavior for overly common terms.

## BM25 scoring

The formula is:

```text
score(query, document) =
    sum over query words w:
        IDF(w)
        × tf(w, document)
        × (k1 + 1)
        / (
            tf(w, document)
            + k1 × (1 - b + b × document_length / average_document_length)
        )
```

The default parameters are:

```text
k1 = 1.5
b  = 0.75
```

### Term frequency

`tf(w, document)` is how often word `w` appears in the PR text.

Repetition helps, but diminishing returns are applied through:

```text
tf × (k1 + 1) / (tf + k1 × length factor)
```

A repeated word will score higher, but not proportionally without limit.

### Document-length normalization

The length factor is:

```text
1 - b + b × document_length / average_document_length
```

With `b = 0.75`:

- Long documents are penalized.
- Very short documents receive less length penalty.
- Normal-length documents are close to the baseline.

### Query behavior

The query is the Jira title and description.

The document is the PR title, description, code summary and optionally files.

The script searches for:

```text
how well each Jira word matches the PR text
```

BM25 does not require exact cosine similarity.

Range:

```text
0 or positive
no fixed upper bound
```

It can be higher because several words match or because rare words match.

The script rounds the score to six decimal places.

## Jaccard identifier-overlap feature

The Jaccard implementation is:

```text
|unique words in both| / |unique words in either|
```

For the PR-Jira pair:

```text
intersection = Jira words ∩ PR words
union        = Jira words ∪ PR words
```

Range:

```text
0.0 = no shared unique words
1.0 = identical unique-word sets
```

The script avoids division by zero:

```text
intersection / max(1, union size)
```

Jaccard ignores word frequency. Repeating a word does not increase its score.

It therefore differs from TF-IDF and BM25.

## Module-to-path feature

The script checks:

```text
ticket module
is in the tokenized PR file-path string
```

Example:

```text
ticket module: auth
PR files:
    src/auth/handler_0.py
    tests/test_auth.py
result: 1
```

The feature is binary:

```text
1 = module appears in file paths
0 = module does not appear
```

This is a structural signal because it does not compare natural-language
phrasing.

Potential limitation:

- It is easy to game if the module name is broad.
- It can fail if file paths use a different naming convention.
- It always compares the actual PR files with the linked ticket module.

## Branch-overlap feature

The script compares:

- Ticket module text.
- PR branch text.

It uses Jaccard overlap.

Example:

```text
ticket module: auth
branch:        change/auth
```

Token sets:

```text
auth
change, auth
```

Overlap is:

```text
1 / 2 = 0.5
```

Range:

```text
0.0 = no overlap
1.0 = complete overlap
```

## Missing-description feature

The script checks:

```text
pr["description"].strip() == ""
```

It stores:

```text
1 = missing or whitespace-only
0 = has text
```

This feature is a direct penalty for uninformative PR descriptions.

It is not a similarity score.

## Feature rows

For each PR, `lexical_features.py` writes:

| Column | Source |
|---|---|
| `pr_id` | PR row |
| `jira_id` | PR-linked ticket |
| `tfidf_cosine` | TF-IDF similarity |
| `bm25` | BM25 ticket-to-PR score |
| `identifier_overlap` | Jaccard overlap |
| `module_path_match` | Module appears in file paths |
| `branch_overlap` | Jaccard between module and branch |
| `missing_description` | Description is empty |
| `is_aligned` | Reported alignment label |
| `misalignment_type` | `none`, `partial`, `unrelated` or `vague` |
| `difficulty` | Easy, medium or hard |
| `split` | Train/selection/calibration/threshold/test |

The rows are in the original PR CSV order.

Values are rounded:

- Cosine: six decimals.
- BM25: six decimals.
- Identifier overlap: six decimals.
- Branch overlap: six decimals.

The binary features remain integer 0 or 1.

## Average-feature summary

After writing the CSV, the script computes averages for:

```text
none
partial
unrelated
vague
```

For each feature, it:

1. Filters rows by mismatch type.
2. Sums the feature values.
3. Divides by the number of rows.

For every row type it also prints the count.

Expected general pattern:

- `none` has the strongest text similarity.
- `unrelated` has weak text and module consistency.
- `partial` falls in a difficult middle range.
- `vague` has the weakest language similarity.

The summary includes all splits and difficulties.

## Pilot TF-IDF script

[`pilot_tfidf_check.py`](./pilot_tfidf_check.py) is a small discrimination
experiment.

It asks:

> Can TF-IDF cosine alone separate aligned from misaligned PR-Jira pairs?

It does not train a classifier.

It uses one score and a label:

```text
score = cosine(Jira text, PR text)
label = is_aligned
```

## Pilot sample selection

The script selects:

- The first 100 training PRs for `easy`.
- The first 100 training PRs for `medium`.
- The first 100 training PRs for `hard`.

It begins with 300 PRs in total.

For each difficulty it:

1. Filters PR rows to `split == train`.
2. Filters to the requested difficulty.
3. Sorts by `created_date`.
4. Takes the first 100 rows.

The text explicitly calls these the oldest training PRs.

## Pilot training vocabulary

The pilot fits separate TF-IDF training inputs.

It adds:

1. Every training ticket text.
2. Every training PR text excluding file paths.

The file text is intentionally excluded.

This gives an independent pure-language cosine score.

It still uses training-only vocabulary.

## Pilot cosine calculation

For the pilot sample:

1. Transform the linked ticket text into one Jira vector per PR.
2. Transform the PR text into one PR vector per PR.
3. Calculate element-wise vector multiplication.
4. Sum sparse elements.
5. Convert the result to a NumPy array.

The final `cosine` array has one score per sampled PR.

## Pilot ROC-AUC

ROC-AUC evaluates how well a continuous score ranks aligned examples above
misaligned examples.

The script calls:

```python
roc_auc_score(labels, cosine_scores)
```

For the pilot:

```text
higher cosine should indicate aligned
lower cosine should indicate misaligned
```

Interpretation:

| AUC | Meaning |
|---:|---|
| 1.0 | Perfect ranking |
| 0.5 | Random ranking |
| below 0.5 | Score has the wrong or counterproductive direction |

ROC-AUC does not require an explicit threshold.

It answers:

> If we choose one aligned PR and one misaligned PR, how often is the aligned
> PR's cosine higher?

The score is always cosine, and the label is `is_aligned`.

## Pilot output table

For each difficulty and for `all`, the script prints:

- PR count.
- Aligned count.
- Misaligned count.
- High-risk share.
- ROC-AUC.

Aligned and misaligned counts are derived from `is_aligned`.

The high-risk share is:

```text
average of is_high_risk
```

It is written as a percentage.

### Current observed pilot results

The supplied pilot output reports:

| Difficulty | PRs | Aligned | Misaligned | High-risk | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Easy | 100 | 61 | 39 | 30% | 0.926 |
| Medium | 100 | 59 | 41 | 46% | 0.901 |
| Hard | 100 | 62 | 38 | 36% | 0.763 |
| All | 300 | 182 | 118 | 37% | 0.860 |

These values describe the current generated benchmark with seed 42.

## Pilot misalignment summary

The second table calculates average cosine for:

```text
none
partial
unrelated
vague
```

The observed benchmark values are:

| Type | PRs | Mean cosine |
|---|---:|---:|
| `none` | 189 | 0.449 |
| `partial` | 44 | 0.135 |
| `unrelated` | 59 | 0.046 |
| `vague` | 8 | 0.000 |

The pattern is informative:

- Correct links have the highest mean.
- Partial mismatches retain some cosine overlap.
- Unrelated mismatches have little overlap.
- Vague mismatches have effectively no language evidence.

## Why hard data performs worse

Hard data combines:

- 75% partial mismatches.
- 25% text noise.
- 5% alignment-label flips.

Therefore, wrong links often:

- Share the same module.
- Share some operation-related words.
- Contain noisy descriptions.
- Occasionally have labels that disagree with the clean truth.

The cosine score is not strong enough to separate all of these cases.

Partial mismatches are especially difficult because they share a module and may
share several words while describing a different operation.

## Data leakage in the full feature script

The feature script has several leakage protections:

1. No hidden audit file is loaded.
2. TF-IDF statistics use training text only.
3. BM25 statistics use training text only.
4. Ticket/PR IDs are removed by tokenization.
5. Text after selection/calibration/threshold/test is not used to fit TF-IDF.
6. PR feature values are calculated from the linked ticket, but ticket text
   is allowed to come from the corresponding split.

One possible semantic leak remains:

- The script uses the PR's linked ticket, not necessarily the true ticket.
- This is intentional. The goal is to evaluate that link.

## Why the pilot uses one 100-row sample per difficulty

This is a pilot, not a full held-out evaluation.

The script limits itself to:

- Training split.
- 300 examples.
- One score.

This makes the result easy to inspect.

It does not use:

- Selection
- Calibration
- Threshold
- Test

The pilot is also not trained on aligned/misaligned labels.

The ROC-AUC is an out-of-model diagnostic.

## Interpretation limitations

The lexical features are intentionally simple.

They have these limitations:

- They ignore synonym meaning beyond limited shared words.
- Token overlap cannot understand context.
- They do not compare the ticket against the PR's correct ticket.
- They only see the ticket currently linked to the PR.
- Partial mismatches are likely to look plausible.
- A description's absence can hide useful evidence.
- File-path matching is too literal.
- Branch naming is assumed to contain the module.
- BM25 is sensitive to document length and term frequencies.

High AUC on this synthetic benchmark should not be treated as proof of real
production performance.

## Relationship to later model stages

The README describes a future or separate stage that uses:

- A bi-encoder.
- A cross-encoder.

That logic is not part of this lexical-analysis folder.

The lexical features are useful as:

- Simple baselines.
- Diagnostic signals.
- Inputs to later models.
- A direct explanation of why each PR looks aligned or misaligned.

TF-IDF cosine, in particular, is not capable of deep semantic comparison.
Bi-encoder and cross-encoder approaches aim to improve that gap.

## Complete file flow

```text
data/pull_requests.csv
data/jira_tickets.csv
        |
        v
common.load_data()
        |
        +-- convert IDs and labels
        +-- convert files_changed to text
        |
        v
lexical_features.py
        |
        +-- fit TF-IDF on training text
        +-- fit BM25 on training text
        +-- compare one linked ticket per PR
        +-- calculate six features
        |
        v
results/features.csv

        |
        +-- pilot_tfidf_check.py can run independently
        |
        v
select 100 oldest training PRs per difficulty
        |
        v
fit TF-IDF on training text only
        |
        v
calculate cosine
        |
        v
calculate ROC-AUC
        |
        v
results/pilot_results.txt
```

## Formula reference

### Jaccard

```text
J(A,B) = |A ∩ B| / |A ∪ B|
```

### Cosine

```text
cos(A,B) = (A · B) / (||A|| × ||B||)
```

Normalized TF-IDF vectors allow:

```text
cos(A,B) = A · B
```

### BM25

```text
score =
    Σ IDF(w)
      × tf(w,d) × (k1 + 1)
      / (
          tf(w,d)
          + k1 × (1 - b + b × document_length / average_document_length)
        )
```

### BM25 IDF

```text
IDF(w) = log(N - n + 0.5) - log(n + 0.5)
```

## Practical reading guide

To inspect the stage manually:

1. Open one PR row in `pull_requests.csv`.
2. Open the ticket named by `jira_id`.
3. Inspect `title`, `description`, `code_change_summary` and `files_changed`.
4. Open the matching row in `results/features.csv`.
5. Compare cosine, BM25, identifier overlap and structural features.
6. Check `misalignment_type`, `difficulty` and `split`.
7. Compare the lexical result with the true label.

The feature row makes it possible to explain a machine-readable mismatch
signal in simple terms:

- Wrong link?
- Low word overlap?
- Wrong module in file paths?
- Missing PR description?
- Hard difficulty or partial mismatch?
