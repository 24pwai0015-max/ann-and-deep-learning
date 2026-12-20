# Run with -Install to install pinned dependencies in the course environment.
param([switch]$Install)

$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '..\..\venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Course virtual environment missing at $python"
}

function Invoke-DuneSensePython {
    & $python -E -s -B @args
    if ($LASTEXITCODE -ne 0) {
        throw "DuneSense setup failed with Python exit code $LASTEXITCODE"
    }
}

Push-Location -LiteralPath $PSScriptRoot
try {
    Invoke-DuneSensePython -c 'import sys; print(sys.executable, sys.version)'
    if ($Install) {
        Invoke-DuneSensePython -m pip --disable-pip-version-check install -r requirements.txt
    }
    Invoke-DuneSensePython -m pip --disable-pip-version-check check
    Invoke-DuneSensePython config.py
    Invoke-DuneSensePython -m pytest -q tests/test_setup.py
}
finally {
    Pop-Location
}
