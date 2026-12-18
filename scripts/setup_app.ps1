[CmdletBinding()]
param([string]$PythonPath)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Get-Command python -CommandType Application -ErrorAction Stop | Select-Object -First 1
$Npm = Get-Command npm.cmd -CommandType Application -ErrorAction Stop | Select-Object -First 1
$null = Get-Command node -CommandType Application -ErrorAction Stop
& $Python.Source -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11 or newer is required"'
if ($LASTEXITCODE -ne 0) { throw 'Python version check failed.' }
& node -e 'if (Number(process.versions.node.split(".")[0]) < 22) process.exit(1)'
if ($LASTEXITCODE -ne 0) { throw 'Node.js 22 or newer is required.' }
$Environment = Join-Path $Root '.app-venv'
$AppPython = if ($PythonPath) { (Resolve-Path -LiteralPath $PythonPath).Path } else { Join-Path $Environment 'Scripts/python.exe' }
if (-not $PythonPath -and -not (Test-Path -LiteralPath $AppPython)) {
    & $Python.Source -m venv $Environment
    if ($LASTEXITCODE -ne 0) { throw 'Application environment creation failed.' }
}
$Requirements = Join-Path $Root 'app/backend/requirements.txt'
if ($PythonPath) {
    & $AppPython -c 'import importlib.metadata as m, pathlib, sys; reqs=[line.split("==") for line in pathlib.Path(sys.argv[1]).read_text().splitlines() if line]; assert all(m.version(name) == version for name,version in reqs), "The selected environment must match the pinned requirements"' $Requirements
    if ($LASTEXITCODE -ne 0) { throw 'Selected Python environment does not contain the pinned dependencies.' }
} else {
    & $AppPython -m pip install --disable-pip-version-check --no-input --timeout 15 --retries 1 --cache-dir (Join-Path ([System.IO.Path]::GetTempPath()) 'spellcontext-pip-cache') -r $Requirements
    if ($LASTEXITCODE -ne 0) { throw 'Backend dependency installation failed.' }
}
Push-Location (Join-Path $Root 'app/frontend')
try {
    & $Npm.Source ci --no-audit --no-fund --cache (Join-Path ([System.IO.Path]::GetTempPath()) 'spellcontext-npm-cache')
    if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' }
    & $Npm.Source run build
    if ($LASTEXITCODE -ne 0) { throw 'Frontend production build failed.' }
} finally { Pop-Location }
& $AppPython (Join-Path $PSScriptRoot 'run_app_backend.py') --verify
if ($LASTEXITCODE -ne 0) { throw 'Artifact verification failed.' }
if ($PythonPath) { Write-Host "Setup complete. Run .\scripts\start_app.ps1 -PythonPath `"$AppPython`"." }
else { Write-Host 'Setup complete. Run .\scripts\start_app.ps1.' }
