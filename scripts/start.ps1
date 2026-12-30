$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$backend = Join-Path $root 'backend'
$python = Join-Path $backend '.venv\Scripts\python.exe'
if (!(Test-Path $python)) { throw 'Run setup.ps1 first' }
$serverArgs = @('-m','uvicorn','app.main:app','--host','127.0.0.1','--port','8000','--ws-max-size','2000000')
if (Test-Path (Join-Path $backend '.env')) { $serverArgs += @('--env-file','.env') }
Start-Process -FilePath $python -WorkingDirectory $backend -ArgumentList $serverArgs
Set-Location (Join-Path $root 'frontend')
npm.cmd run dev -- --host 127.0.0.1
