$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
if (Get-Command py -ErrorAction SilentlyContinue) {
    py -3.12 -m venv backend\.venv
} else {
    python -m venv backend\.venv
}
if ($LASTEXITCODE) { throw 'Python 3.12 virtual environment creation failed' }
$python = (Resolve-Path backend\.venv\Scripts\python.exe).Path
& $python -m pip install --upgrade pip
if ($LASTEXITCODE) { throw 'pip upgrade failed' }
& $python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE) { throw 'CPU PyTorch installation failed' }
& $python -m pip install -r backend\requirements.txt
if ($LASTEXITCODE) { throw 'Backend installation failed' }
& $python -m pip check
if ($LASTEXITCODE) { throw 'Dependency check failed' }
Push-Location frontend
try {
    npm.cmd ci
    if ($LASTEXITCODE) { throw 'Frontend installation failed' }
    npm.cmd run build
    if ($LASTEXITCODE) { throw 'Frontend build failed' }
} finally { Pop-Location }
Write-Host 'Ready. Run scripts\start.ps1 from the project directory.'
