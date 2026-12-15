@echo off
rem Runs diarize_ass.py with the .venv made by setup.ps1. All arguments are passed through:
rem   .\diarize.cmd episode.mp4 episode.ass      (sound and picture)
rem   .\diarize.cmd episode.wav episode.ass      (sound only)
rem   .\diarize.cmd clip.wav episode.ass --offset 0:01:15.38
setlocal
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Run setup first:  powershell -ExecutionPolicy Bypass -File setup.ps1
  exit /b 1
)
set "PYTHONWARNINGS=ignore"
"%PY%" "%~dp0diarize_ass.py" %*
exit /b %ERRORLEVEL%
