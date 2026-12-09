@echo off
rem FLOODLINE AI - Windows launcher using the project's existing virtual environment.
rem Usage: double-click, or run "run_demo.bat" from a terminal in any directory.
setlocal
cd /d "%~dp0"

echo ============================================================
echo  FLOODLINE AI -- Intel Safe Bengaluru
echo  Simulator-trained depth estimates. Not a real-world forecast.
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found: .venv\Scripts\python.exe
    echo.
    echo Create it once with:
    echo     py -3.11 -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

if not exist "models\flood_cnn.xml" (
    echo [WARN] models\flood_cnn.xml is missing.
    echo        The game will start in simulator fallback mode instead of OpenVINO.
    echo.
)

echo Launching with the existing virtual environment...
echo   Controls: H for help, T historical storm, A advise, G terrain, R+Y reset.
echo.

".venv\Scripts\python.exe" main.py
set "EXITCODE=%ERRORLEVEL%"

if not "%EXITCODE%"=="0" (
    echo.
    echo [ERROR] The application exited with code %EXITCODE%.
    echo         Read the traceback above, or run this to check the environment:
    echo             .venv\Scripts\python.exe -m pytest tests -q
    echo.
    pause
    exit /b %EXITCODE%
)

endlocal
exit /b 0
