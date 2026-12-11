<#
.SYNOPSIS
    Reproducible Python 3.11 environment setup for FLOODLINE AI on Intel Windows.
.DESCRIPTION
    Creates `.venv`, installs core Pygame + ML CPU dependencies (`requirements.txt` +
    PyTorch/ONNX Runtime CPU), and optionally installs OpenVINO when `-InstallOpenVINO`
    is passed. Does not modify trained checkpoints or datasets.
#>
param(
    [switch]$InstallOpenVINO
)

$ErrorActionPreference = "Stop"

Write-Host "=== FLOODLINE AI: Intel Windows Setup ===" -ForegroundColor Cyan
py -3.11 -c "import sys, platform; print('Python:', sys.version); print('Arch:', platform.machine())"

if (-not (Test-Path ".venv")) {
    py -3.11 -m venv .venv
}

$PyExe = ".\.venv\Scripts\python.exe"
& $PyExe -m pip install --upgrade pip
& $PyExe -m pip install -r requirements.txt pytest
& $PyExe -m pip install torch onnx onnxruntime

if ($InstallOpenVINO) {
    Write-Host "Installing optional OpenVINO runtime..." -ForegroundColor Yellow
    & $PyExe -m pip install "openvino>=2026.5.0"
} else {
    Write-Host "Skipping OpenVINO (optional). Pass -InstallOpenVINO to include OpenVINO IR checks." -ForegroundColor Gray
}

Write-Host "`nRunning offline Intel Windows verification (CPU ONNX/PyTorch + Parity + Latency)..." -ForegroundColor Cyan
if ($InstallOpenVINO) {
    & $PyExe scripts/intel_windows_verify.py --test-openvino
} else {
    & $PyExe scripts/intel_windows_verify.py
}

Write-Host "`nTo launch interactive native desktop UI:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\python.exe -m game.main"
