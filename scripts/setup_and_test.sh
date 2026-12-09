#!/usr/bin/env bash
# Set up the project's virtual environment and run every check (lint, typecheck, tests, eval).
# Usage: bash scripts/setup_and_test.sh
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
VENV=".venv"

if [ ! -d "$VENV" ]; then
  echo "==> Creating virtual environment in $VENV"
  "$PYTHON" -m venv "$VENV"
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"

echo "==> Installing project and dev dependencies"
python -m pip install -q --upgrade pip
python -m pip install -q -e ".[dev]"

echo "==> Lint";       make lint
echo "==> Typecheck";  make typecheck
echo "==> Tests";      make test
echo "==> Eval (lite)"; make eval-lite

echo "==> All checks passed"
