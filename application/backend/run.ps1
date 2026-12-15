# SilentVoice local app launcher (PowerShell).
#
# Usage:
#   ./application/backend/run.ps1                 # start app on 127.0.0.1:8000
#   ./application/backend/run.ps1 -Port 8100
#   ./application/backend/run.ps1 -SelfTest       # headless end-to-end check
#
# Python resolution order:
#   1. $env:SILENTVOICE_PYTHON  (set this to your venv's python.exe)
#   2. .\.venv\Scripts\python.exe  (repo-local venv if you create one)
#   3. python  (whatever is on PATH; must have numpy + torch)
#
# Weights, datasets and the local venv stay out of git (see .gitignore).
param(
    [int]$Port = 8000,
    [string]$AppHost = "127.0.0.1",
    [switch]$SelfTest,
    [switch]$EnableTts,
    [switch]$NoCheckpoint
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

function Resolve-Python {
    if ($env:SILENTVOICE_PYTHON -and (Test-Path $env:SILENTVOICE_PYTHON)) { return $env:SILENTVOICE_PYTHON }
    $venv = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path $venv) { return $venv }
    $onPath = (Get-Command python -ErrorAction SilentlyContinue)
    if ($onPath) { return $onPath.Source }
    throw "No Python found. Set SILENTVOICE_PYTHON to your venv python.exe (needs numpy + torch)."
}

$Py = Resolve-Python
$env:PYTHONPATH = $RepoRoot
Write-Host "SilentVoice launcher"
Write-Host "  python : $Py"
Write-Host "  root   : $RepoRoot"

$ModuleArgs = @("-P", "-B", "-m", "application.backend.run")
if ($SelfTest) {
    $ModuleArgs += "--self-test"
} else {
    $ModuleArgs += @("--host", $AppHost, "--port", "$Port")
    if ($EnableTts)     { $ModuleArgs += "--enable-tts" }
    if ($NoCheckpoint)  { $ModuleArgs += "--no-checkpoint" }
}

& $Py @ModuleArgs
