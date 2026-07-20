#!/usr/bin/env bash
# Bootstrap a fresh machine to run this project's tests.
# Usage: ./scripts/bootstrap.sh
set -euo pipefail

if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi

./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install click
./.venv/bin/python -m pip install nltk
./.venv/bin/python -m pip install -e ".[dev]"

echo
echo "Done. Activate with: source .venv/bin/activate"
echo "Then run: pytest -v"
