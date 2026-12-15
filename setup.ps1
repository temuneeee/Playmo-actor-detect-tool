# One-time setup: creates .venv next to this script and installs the pipeline.
# Run from PowerShell:  powershell -ExecutionPolicy Bypass -File setup.ps1
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

if (-not (Test-Path .venv)) { python -m venv .venv }
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

& $py -m pip install --upgrade pip
# CPU build of PyTorch (works everywhere; the speaker model is small enough for CPU)
& $py -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Warning 'ffmpeg is not on PATH: videos and most audio formats will not work, only .wav/.flac (winget install Gyan.FFmpeg).'
}
Write-Host "`nReady. Example:`n  .\diarize.cmd episode.mp4 episode.ass"
