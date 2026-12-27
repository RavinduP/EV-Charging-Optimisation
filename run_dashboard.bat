@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" goto setup_needed
".venv\Scripts\python.exe" -m streamlit version >nul
if errorlevel 1 goto setup_needed
".venv\Scripts\python.exe" -m streamlit run "dashboard/app.py" --server.address 127.0.0.1 %*
set "APP_EXIT=%ERRORLEVEL%"
popd
exit /b %APP_EXIT%

:setup_needed
echo Run setup.bat first to create the local environment and install the dashboard dependencies.
popd
exit /b 1
