#!/usr/bin/env bash
# Runs the three PRISM scripts in order. Uses .venv/bin/python if it exists, else python3.
set -e
cd "$(dirname "$0")"
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python

echo "=== Step 1: generate synthetic data ==="
$PY 1_data_generation/generate_data.py
echo
echo "=== Step 2a: lexical + structural features ==="
$PY 2_lexical_analysis/lexical_features.py
echo
echo "=== Step 2b: pilot TF-IDF check ==="
$PY 2_lexical_analysis/pilot_tfidf_check.py
