#!/usr/bin/env bash
set -euo pipefail

if command -v python >/dev/null 2>&1; then
	PYTHON_BIN="python"
elif command -v python3 >/dev/null 2>&1; then
	PYTHON_BIN="python3"
elif command -v py >/dev/null 2>&1; then
	PYTHON_BIN="py -3"
elif command -v cmd.exe >/dev/null 2>&1; then
	PYTHON_BIN="cmd.exe /c py -3"
else
	echo "Python not found. Install Python 3.10+ and ensure it is on PATH." >&2
	exit 1
fi

$PYTHON_BIN scripts/download_subset.py --dataset visualgenome --seed 42 --n 1000
