#!/usr/bin/env bash
# One-time setup: creates .venv inside this folder and installs the 4 pinned packages.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

python_bin="${PYTHON_BIN:-$(command -v python3 || true)}"
if [[ -z "$python_bin" ]]; then
    echo "python3 not found. Install Python 3.10 or newer." >&2; exit 1
fi
"$python_bin" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || {
    echo "Python 3.10+ required; found $("$python_bin" --version 2>&1)" >&2; exit 1; }

if [[ ! -x .venv/bin/python ]]; then
    echo "Creating virtual environment in .venv ..."
    "$python_bin" -m venv .venv || {
        echo "Could not create a venv. On Ubuntu run: sudo apt install python3-venv" >&2; exit 1; }
fi

if .venv/bin/python -c 'import numpy, sklearn, rank_bm25, pytest' 2>/dev/null; then
    echo "Packages already installed."
else
    echo "Installing packages (needs internet once) ..."
    .venv/bin/python -m pip install --quiet --upgrade pip
    .venv/bin/python -m pip install --quiet -r requirements.txt
fi

.venv/bin/python -m pytest -q tests >/dev/null && echo "Self-check passed (16 unit tests)."
echo "Setup complete. Run the demo with:  ./run_demo.sh"
