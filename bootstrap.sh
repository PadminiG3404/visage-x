#!/usr/bin/env bash
set -euo pipefail

# Resolve Python executable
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

# Create virtual environment
$PYTHON_BIN -m venv .venv

# Activate virtual environment
if [ -f ".venv/bin/activate" ]; then
  # Linux/macOS
  source .venv/bin/activate
else
  # Windows (Git Bash)
  source .venv/Scripts/activate
fi

# Upgrade pip
python -m pip install --upgrade pip

# Install dependencies
python -m pip install -r requirements.txt

# Install torch-geometric on Windows (CPU) using official wheels
if [ "$(uname -s | tr '[:upper:]' '[:lower:]')" = "msys" ] || [ "$(uname -s | tr '[:upper:]' '[:lower:]')" = "mingw64_nt" ]; then
  TORCH_VERSION=$(python - <<EOF
import torch
print(torch.__version__.split('+')[0])
EOF
)
  python -m pip install torch-geometric -f "https://data.pyg.org/whl/torch-${TORCH_VERSION}+cpu.html"
fi

# Validate environment
python -c "import torch, transformers, networkx, captum; print('env OK')"
