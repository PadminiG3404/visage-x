# Bootstrap script for Windows PowerShell
$ErrorActionPreference = "Stop"

# Resolve Python
$python = "python"
if (-not (Get-Command $python -ErrorAction SilentlyContinue)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $python = "py -3"
    }
    else {
        throw "Python not found. Install Python 3.10+ and ensure it is on PATH."
    }
}

# Create virtual environment
& $python -m venv .venv

# Activate
. .venv\Scripts\Activate.ps1

# Upgrade pip and install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }

# Install torch-geometric on Windows using official wheels
$torchVersion = (python -c "import torch; print(torch.__version__.split('+')[0])").Trim()
if (-not $torchVersion) { throw "Torch not installed; cannot install torch-geometric." }

$pygIndex = "https://data.pyg.org/whl/torch-$torchVersion+cpu.html"
python -m pip install torch-geometric -f $pygIndex
if ($LASTEXITCODE -ne 0) { throw "torch-geometric installation failed." }

# Validate environment
python -c "import torch, transformers, networkx, captum; print('env OK')"
