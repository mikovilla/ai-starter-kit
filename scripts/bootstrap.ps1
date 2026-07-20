# Bootstrap a fresh machine to run this project's tests.
# Usage: powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1

$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv")) {
    python -m venv .venv
}

.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install click
.\.venv\Scripts\python.exe -m pip install nltk
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

Write-Host "`nDone. Activate with: .\.venv\Scripts\Activate.ps1"
Write-Host "Then run: .\.venv\Scripts\pytest.exe -v"
