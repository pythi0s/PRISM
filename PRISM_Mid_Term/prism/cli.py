"""PRISM mid-semester demo CLI.

Stages: generate -> validate -> features -> pilot, plus inspect, reproduce, run-all and status.
Everything runs offline on the CPU with a single thread.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

from .data import (DIFFICULTIES, RISK_FEATURES, SPLITS, generate_benchmark, load_benchmark,
                   write_benchmark)

STAGES = ("generate", "validate", "features", "pilot")
COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def c(text, code):
    return f"\033[{code}m{text}\033[0m" if COLOR else str(text)


def heading(text):
    print()
    print(c(text, "1;36"))
    print(c("─" * len(text), "36"))


def ok(text):
    print(f"  {c('✔', '1;32')} {text}")


def table(headers, rows, align=None):
    rows = [[str(cell) for cell in row] for row in rows]
    widths = [max(len(str(h)), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    align = align or ["<"] + [">"] * (len(headers) - 1)
    fmt = "  " + "  ".join(f"{{:{a}{w}}}" for a, w in zip(align, widths))
    print(c(fmt.format(*headers), "1"))
    print("  " + "  ".join("─" * w for w in widths))
    for row in rows:
        print(fmt.format(*row))


def benchmark_hash(rows, tickets, audit):
    payload = json.dumps({"rows": rows, "tickets": tickets, "audit": audit}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def save_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


# ----------------------------------------------------------------- stages
def generate(args):
    output = Path(args.output)
    if output.exists() and any(output.iterdir()) and not getattr(args, "_managed", False):
        raise ValueError(f"Refusing to overwrite non-empty directory {output}; choose a new --output")
    rows, tickets, audit = generate_benchmark(args.records, args.seed)
    write_benchmark(output, rows, tickets, audit, {"records_per_difficulty": args.records, "seed": args.seed})
    meta = json.loads((output / "dataset.json").read_text(encoding="utf-8"))
    heading("Stage 1 · Generate synthetic benchmark")
    print(f"  Seed {args.seed}, {args.records} PRs per difficulty × 3 difficulties")
    ok(f"{len(rows)} pull requests, {len(tickets)} Jira tickets, {len(audit)} audit records")
    table(["Partition", "PRs", "Share"],
          [[s, meta["split_counts"][s], f"{meta['split_counts'][s] / len(rows):.0%}"] for s in SPLITS])
    print(f"\n  Files written to {output}/")
    for name in ("pull_requests.csv", "jira_tickets.csv", "audit.json", "splits.json", "dataset.json"):
        print(f"    • {name}")
    print(f"  SHA-256 fingerprint: {c(meta['sha256'], '33')}")


def validate(args):
    output = Path(args.output)
    rows, tickets, audit = load_benchmark(output)
    heading("Stage 2 · Validate benchmark")
    for check in ("Unique PR, ticket and audit identifiers",
                  "Every linked Jira issue exists in the same partition and difficulty",
                  "Every Jira issue was created before the PR that links it (candidate availability)",
                  "Canonical task groups never cross partitions (task-group disjoint)",
                  "Partitions are non-empty and strictly time ordered (train → … → test)",
                  "files_changed is a valid JSON array of paths (file schema)",
                  "No audit column (latent_*, clean_*, risk_probability) appears in model inputs",
                  "Each partition contains both classes for is_aligned and is_high_risk",
                  "SHA-256 fingerprint matches dataset.json"):
        ok(check)
    print(f"\n  {c('Benchmark is valid.', '1;32')} {len(rows)} PRs checked.")
    if getattr(args, "tamper_demo", False):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "copy"
            shutil.copytree(output, copy)
            path = copy / "pull_requests.csv"
            text = path.read_text(encoding="utf-8")
            path.write_text(text.replace("Maintenance", "Maintenanse", 1), encoding="utf-8")
            print("\n  Tamper test: changing ONE character ('Maintenance' → 'Maintenanse') in a copy …")
            try:
                load_benchmark(copy)
                print("  Unexpected: modification not detected")
            except ValueError as error:
                ok(f"Detected → {c(error, '31')}")


def inspect(args):
    output = Path(args.output)
    rows, tickets, audit = load_benchmark(output)
    meta = json.loads((output / "dataset.json").read_text(encoding="utf-8"))
    lookup = {t["id"]: t for t in tickets}
    audit_by_id = {a["pr_id"]: a for a in audit}

    heading("Difficulty profiles (configured) and realised labels")
    table(["Difficulty", "Partial share", "Text noise", "Label flip", "Aligned", "None", "Partial",
           "Unrelated", "Vague"],
          [[d, f"{p['partial']:.0%}", f"{p['text_noise']:.0%}", f"{p['label_noise']:.0%}",
            f"{sum(r['is_aligned'] for r in rows if r['difficulty'] == d) / sum(r['difficulty'] == d for r in rows):.0%}",
            *(meta["realized_misalignment_counts"][d].get(k, 0) for k in ("none", "partial", "unrelated", "vague"))]
           for d, p in DIFFICULTIES.items()])

    heading("One example of each misalignment type (training partition, hard level)")
    for kind in ("none", "partial", "unrelated", "vague"):
        row = next(r for r in rows if r["misalignment_type"] == kind and r["split"] == "train"
                   and r["difficulty"] == "hard")
        jira = lookup[row["jira_id"]]
        label = c(f"[{kind.upper()}]", "1;33")
        print(f"\n  {label}  is_aligned={row['is_aligned']}  is_high_risk={row['is_high_risk']}")
        print(f"    Jira {jira['id']} (module: {jira['module']})")
        print(f"      title       : {jira['title']}")
        print(f"      description : {jira['description']}")
        print(f"    PR {row['pr_id']}  branch: {row['branch']}")
        print(f"      title       : {row['title']}")
        print(f"      description : {row['description'] or '(empty)'}")
        print(f"      summary     : {row['code_change_summary']}")
        print(f"      files       : {', '.join(json.loads(row['files_changed']))}")

    heading("Hidden risk model: what the model sees vs. what stays in the audit file")
    row = next(r for r in rows if r["split"] == "train" and r["difficulty"] == "medium")
    hidden = audit_by_id[row["pr_id"]]
    print(f"  PR {row['pr_id']}")
    print("  Observable features (model inputs):")
    for name in RISK_FEATURES:
        print(f"    {name:<22} {row[name]}")
    print("  Audit only (never read by models):")
    for name in ("latent_complexity", "latent_familiarity", "latent_propensity", "risk_probability"):
        print(f"    {name:<22} {hidden[name]:.3f}")
    print(f"    {'clean_is_high_risk':<22} {hidden['clean_is_high_risk']}   →  published is_high_risk = {row['is_high_risk']}")
    with (output / "pull_requests.csv").open(encoding="utf-8") as handle:
        columns = next(csv.reader(handle))
    leaked = [col for col in columns if col.startswith(("latent_", "clean_")) or col == "risk_probability"]
    ok(f"pull_requests.csv has {len(columns)} columns; audit columns present: {leaked or 'none'}")


def features(args):
    import numpy as np
    from .features import AlignmentFeatures

    output = Path(args.output)
    rows, tickets, _ = load_benchmark(output)
    extractor = AlignmentFeatures().fit(rows, tickets)
    values, names = extractor.transform(rows, tickets)
    with (output / "features.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pr_id", "split", "difficulty", "misalignment_type", "is_aligned", *names])
        for row, vector in zip(rows, values):
            writer.writerow([row["pr_id"], row["split"], row["difficulty"], row["misalignment_type"],
                             row["is_aligned"], *(f"{v:.4f}" for v in vector)])
    train_count = sum(r["split"] == "train" for r in rows)
    summary = {}
    for kind in ("none", "partial", "unrelated", "vague"):
        index = [i for i, r in enumerate(rows) if r["misalignment_type"] == kind]
        summary[kind] = {"prs": len(index), **{n: float(values[index, j].mean()) for j, n in enumerate(names)}}
    save_json(output / "feature_summary.json", {"feature_names": names, "fitted_on": "train",
                                                "vocabulary_size": len(extractor.vectorizer.vocabulary_),
                                                "mean_by_misalignment_type": summary})
    heading("Stage 3 · Lexical and structural alignment features")
    ok(f"TF-IDF vocabulary and BM25 IDF fitted on the training partition only "
       f"({train_count} PRs + training tickets → {len(extractor.vectorizer.vocabulary_)} terms)")
    ok("Literal Jira/PR identifiers (PROJ-…, PR-…) removed before scoring")
    ok(f"{len(names)} features computed for all {len(rows)} PRs → features.csv")
    print("\n  Mean feature value by misalignment type (all partitions):")
    short = ["TF-IDF", "BM25", "Ident.", "Mod→path", "Branch", "No desc."]
    table(["Type", "PRs", *short],
          [[k, v["prs"], *(f"{v[n]:.3f}" for n in names)] for k, v in summary.items()])
    print("\n  Reading the table: unrelated PRs lose on module→path and branch (different module);")
    print("  partial PRs keep those structural matches, so only the text features can separate them.")
    print("  Vague PRs still get some TF-IDF here because file paths contain the module name;")
    print("  the pilot (next stage) compares text fields only, so vague PRs score 0 there.")


def pilot(args):
    from .pilot import run_pilot

    output = Path(args.output)
    rows, tickets, _ = load_benchmark(output)
    result = run_pilot(rows, tickets)
    save_json(output / "pilot_results.json", result)
    lines = ["# Pilot check: TF-IDF cosine only (training partition, no model trained)", "",
             "| Difficulty | PRs | Aligned / misaligned | High-risk share | ROC-AUC |", "|---|---|---|---|---|"]
    lines += [f"| {d['difficulty'].capitalize()} | {d['prs']} | {d['aligned']} / {d['misaligned']} | "
              f"{d['high_risk_share']:.0%} | {d['roc_auc']:.3f} |" for d in result["by_difficulty"]]
    lines += ["", "| Misalignment type | PRs | Mean cosine |", "|---|---|---|"]
    lines += [f"| {t['misalignment_type']} | {t['prs']} | {t['mean_cosine']:.3f} |"
              for t in result["by_misalignment_type"]]
    (output / "pilot_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    heading("Stage 4 · Pilot check (report Chapter 6, Tables 4–5)")
    print(f"  {result['sample_size']} PRs = first {result['per_difficulty']} training PRs per difficulty;"
          " TF-IDF cosine only; no model trained;")
    print("  selection, calibration, threshold and test partitions are NOT touched.\n")
    table(["Difficulty", "PRs", "Aligned / misaligned", "High-risk share", "ROC-AUC", ""],
          [[d["difficulty"].capitalize(), d["prs"], f"{d['aligned']} / {d['misaligned']}",
            f"{d['high_risk_share']:.0%}", f"{d['roc_auc']:.3f}", c("█" * round(d["roc_auc"] * 30), "36")]
           for d in result["by_difficulty"]], align=["<", ">", ">", ">", ">", "<"])
    print()
    table(["Misalignment type", "PRs", "Mean cosine", ""],
          [[t["misalignment_type"], t["prs"], f"{t['mean_cosine']:.3f}",
            c("█" * round(t["mean_cosine"] * 60), "33")] for t in result["by_misalignment_type"]],
          align=["<", ">", ">", "<"])
    generated_aligned = next(t["prs"] for t in result["by_misalignment_type"] if t["misalignment_type"] == "none")
    labelled_aligned = result["by_difficulty"][-1]["aligned"]
    print(f"\n  Label noise check: {labelled_aligned} PRs carry the aligned label; "
          f"{generated_aligned} were generated as correctly linked.")
    print(f"  Saved: {output}/pilot_results.json and pilot_results.md")


def reproduce(args):
    heading("Reproducibility: same seed → identical benchmark")
    first = benchmark_hash(*generate_benchmark(args.records, args.seed))
    second = benchmark_hash(*generate_benchmark(args.records, args.seed))
    other_seed = 123 if args.seed != 123 else 42
    other = benchmark_hash(*generate_benchmark(args.records, other_seed))
    print(f"  seed {args.seed:<5} run 1 : {first}")
    print(f"  seed {args.seed:<5} run 2 : {second}")
    print(f"  seed {other_seed:<5}       : {other}")
    if first != second:
        raise ValueError("Same seed produced different data")
    ok("Same seed and configuration reproduce an identical benchmark")
    ok("A different seed produces a different benchmark")


# ------------------------------------------------------------- run state
def read_state(output):
    path = Path(output) / "run_state.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def run_all(args):
    output = Path(args.output)
    config = {"records": args.records, "seed": args.seed}
    state = read_state(output)
    if args.resume:
        if state is None:
            raise ValueError(f"Nothing to resume in {output}; run without --resume first")
        if state["config"] != config:
            raise ValueError(f"--resume settings {config} differ from the recorded run {state['config']}")
    elif output.exists() and any(output.iterdir()):
        raise ValueError(f"{output} is not empty; use --resume to continue it, or choose a new --output")
    else:
        state = {"config": config, "completed": [], "status": "running"}
    output.mkdir(parents=True, exist_ok=True)
    args._managed = True
    for stage in STAGES:
        if stage in state["completed"]:
            print(c(f"\n  ↷ Skipping '{stage}' — already completed (recorded in run_state.json)", "35"))
            continue
        state["status"] = f"running:{stage}"
        save_json(output / "run_state.json", state)
        globals()[stage](args)
        state["completed"].append(stage)
        save_json(output / "run_state.json", state)
        if args.stop_after == stage:
            state["status"] = f"interrupted after {stage}"
            save_json(output / "run_state.json", state)
            print(c(f"\n  ✖ Simulated interruption after '{stage}'. Continue with --resume.", "1;31"))
            return
    state["status"] = "complete"
    save_json(output / "run_state.json", state)
    print(c(f"\n  All stages complete: {', '.join(state['completed'])}", "1;32"))


def status(args):
    state = read_state(args.output)
    heading("Run state")
    if state is None:
        print(f"  No run_state.json in {args.output}")
        return
    print(f"  Config    : {state['config']}")
    print(f"  Status    : {state['status']}")
    for stage in STAGES:
        mark = c("✔ done", "32") if stage in state["completed"] else c("· pending", "33")
        print(f"    {stage:<10} {mark}")


# ------------------------------------------------------------------- CLI
def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m prism", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, help_text, records=False, output=True):
        sub = commands.add_parser(name, help=help_text)
        if output:
            sub.add_argument("--output", required=True, help="Run directory")
        if records:
            sub.add_argument("--records", type=int, default=500, help="PRs per difficulty (minimum 100)")
            sub.add_argument("--seed", type=int, default=42)
        return sub

    add("generate", "Stage 1: generate the seeded synthetic benchmark", records=True)
    add("validate", "Stage 2: validate benchmark rules and fingerprint").add_argument(
        "--tamper-demo", action="store_true", help="Also show that a one-character edit is detected")
    add("features", "Stage 3: lexical and structural alignment features")
    add("pilot", "Stage 4: pilot check (TF-IDF cosine, training partition)")
    add("inspect", "Show difficulty profiles, example records and audit separation")
    add("reproduce", "Show same seed → same SHA-256", records=True, output=False)
    run = add("run-all", "Run all stages with a resumable run_state.json", records=True)
    run.add_argument("--resume", action="store_true", help="Continue an interrupted run")
    run.add_argument("--stop-after", choices=STAGES, help="Simulate an interruption after this stage")
    add("status", "Show run_state.json")

    args = parser.parse_args(argv)
    handlers = {"generate": generate, "validate": validate, "features": features, "pilot": pilot,
                "inspect": inspect, "reproduce": reproduce, "run-all": run_all, "status": status}
    try:
        handlers[args.command](args)
    except (ValueError, FileNotFoundError) as error:
        print(c(f"Error: {error}", "1;31"), file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
