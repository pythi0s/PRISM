#!/usr/bin/env bash
# Guided PRISM mid-semester demo.
#   ./run_demo.sh          step by step (press Enter between steps)
#   ./run_demo.sh --auto   run everything without pauses
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

AUTO=0
[[ "${1:-}" == "--auto" ]] && AUTO=1
RUN=demo_run
PY=.venv/bin/python
TOTAL=8

if [[ ! -x "$PY" ]] || ! "$PY" -c 'import numpy, sklearn, rank_bm25, pytest' 2>/dev/null; then
    echo "Environment not ready; running ./setup.sh first ..."
    ./setup.sh || exit 1
fi

bold=$'\033[1m'; cyan=$'\033[1;36m'; dim=$'\033[2m'; reset=$'\033[0m'
[[ -t 1 ]] || { bold=""; cyan=""; dim=""; reset=""; }

step() {
    local n=$1 title=$2 say=$3
    echo
    echo "${cyan}══════════════════════════════════════════════════════════════════════${reset}"
    echo "${cyan} STEP $n/$TOTAL · $title${reset}"
    echo "${dim} $say${reset}"
    echo "${cyan}══════════════════════════════════════════════════════════════════════${reset}"
}

pause() {
    if [[ $AUTO -eq 0 && -t 0 ]]; then
        echo
        read -r -p "${bold}Press Enter for the next step …${reset}" _
    fi
}

run() {
    echo "${dim}\$ $*${reset}"
    "$@" || { echo "Command failed: $*" >&2; exit 1; }
}

rm -rf "$RUN"
clear 2>/dev/null || true
echo "${bold}PRISM · Pull Request Intelligence for Semantic Mapping${reset}"
echo "Mid-semester demo: Phase 2 (synthetic benchmark) and Phase 3 lexical/structural features"
echo "Runs fully offline on the CPU. Output folder: $RUN/"
pause

step 1 "Reproducibility" \
     "Every record comes from a fixed seed: same seed + same config → identical benchmark (same SHA-256)."
run "$PY" -m prism reproduce --records 500 --seed 42
pause

step 2 "Generate and validate the benchmark (staged CLI)" \
     "Stage 1 generates 1,500 PRs; stage 2 runs the validator. We simulate an interruption after stage 2."
run "$PY" -m prism run-all --output "$RUN" --records 500 --seed 42 --stop-after validate
pause

step 3 "Run-state file" \
     "run_state.json records finished stages, so an interrupted run continues without repeating work."
run "$PY" -m prism status --output "$RUN"
pause

step 4 "Inside the benchmark" \
     "Difficulty profiles, one example of each misalignment type, and the hidden risk model / audit split."
run "$PY" -m prism inspect --output "$RUN"
pause

step 5 "Tamper detection" \
     "The SHA-256 fingerprint catches even a one-character change to the data."
run "$PY" -m prism validate --output "$RUN" --tamper-demo
pause

step 6 "Resume: lexical + structural features and the pilot check" \
     "Resuming skips completed stages, computes the Phase 3 features, then the TF-IDF pilot (slides 10–11)."
run "$PY" -m prism run-all --output "$RUN" --records 500 --seed 42 --resume
run "$PY" -m prism status --output "$RUN"
pause

step 7 "Unit tests" \
     "Seed reproducibility, paraphrase variation, chronology, schemas, hidden-variable exclusion, train-only vocabulary, resume."
run "$PY" -m pytest -v tests
pause

step 8 "Outputs" \
     "Everything produced by this run."
ls -1 "$RUN"
echo
echo "Pilot tables (same numbers as slides 10–11):"
cat "$RUN/pilot_results.md"
echo
echo "${bold}Demo complete.${reset}"
