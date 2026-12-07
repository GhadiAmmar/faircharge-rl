#!/usr/bin/env bash
# Owner: C (task C8). One-command reproduction; --quick runs on a fresh clone in under 15 minutes, without an ACN
# token. All the work is in scripts/reproduce.py, so Windows can run the same thing without bash:
#     python scripts\reproduce.py --quick
# Usage: bash scripts/reproduce.sh [--quick] [--n N] [--jobs J] [--out DIR] [--skip-tests]
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
command -v "$PY" >/dev/null 2>&1 || PY=python3
exec "$PY" scripts/reproduce.py "$@"
