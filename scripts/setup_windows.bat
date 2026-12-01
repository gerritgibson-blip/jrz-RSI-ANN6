@echo off
REM ---------------------------------------------------------------------------
REM  PC-Delta LM - Windows setup (CUDA or CPU)
REM  Usage:  scripts\setup_windows.bat            (auto: tries CUDA 13.0, 12.8, 12.6)
REM          scripts\setup_windows.bat cu128      (force one CUDA build)
REM          scripts\setup_windows.bat cpu        (no GPU)
REM  Needs: Python 3.10-3.13 (64-bit) on PATH, and an NVIDIA driver for CUDA.
REM ---------------------------------------------------------------------------
setlocal enabledelayedexpansion
cd /d "%~dp0\.."

where python >nul 2>nul || (echo Python not found. Install it from https://www.python.org/downloads/ and tick "Add to PATH". & exit /b 1)

if not exist .venv (
  echo Creating virtual environment .venv ...
  python -m venv .venv || exit /b 1
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip >nul

set TARGET=%1
if "%TARGET%"=="" set TARGET=auto

if /i "%TARGET%"=="cpu" (
  python -m pip install torch --index-url https://download.pytorch.org/whl/cpu || exit /b 1
  goto :pkg
)
if /i not "%TARGET%"=="auto" (
  python -m pip install torch --index-url https://download.pytorch.org/whl/%TARGET% || exit /b 1
  goto :pkg
)
for %%C in (cu130 cu128 cu126) do (
  echo Trying PyTorch with %%C ...
  python -m pip install torch --index-url https://download.pytorch.org/whl/%%C && goto :pkg
)
echo Could not install a CUDA build of PyTorch. Falling back to CPU.
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu || exit /b 1

:pkg
python -m pip install -e . || exit /b 1
echo.
python -c "import torch;print('torch',torch.__version__,'| CUDA available:',torch.cuda.is_available(),'|',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
echo.
echo Setup done. Next:  scripts\run_demo.bat
endlocal
