@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "VENV_PYTHON=.venv\Scripts\python.exe"
if exist "%VENV_PYTHON%" goto check_venv

py -3.12 -c "import struct,sys; sys.exit(not (sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8))" 2>nul
if errorlevel 1 goto check_path
py -3.12 -m venv .venv
if errorlevel 1 goto failed
goto check_venv

:check_path
python -c "import struct,sys; sys.exit(not (sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8))" 2>nul
if errorlevel 1 goto version_error
python -m venv .venv
if errorlevel 1 goto failed

:check_venv
"%VENV_PYTHON%" -c "import struct,sys; sys.exit(not (sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8))"
if errorlevel 1 goto version_error
"%VENV_PYTHON%" -m pip install -r requirements-submission.txt
if errorlevel 1 goto failed
"%VENV_PYTHON%" -m pip check
if errorlevel 1 goto failed
echo Setup complete. Run run_dashboard.bat to launch.
popd
exit /b 0

:version_error
echo Python 3.12 64-bit is required. Install it, or use a fresh extraction if .venv uses another version.
:failed
echo Setup failed. Review the messages above.
popd
exit /b 1
