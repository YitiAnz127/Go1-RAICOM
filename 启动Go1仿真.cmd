@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
if not defined GO1_PY if exist "%~dp0.venv\Scripts\python.exe" set "GO1_PY=%~dp0.venv\Scripts\python.exe"
if not defined GO1_PY if exist "%~dp0.go1-python.local" set /p "GO1_PY="<"%~dp0.go1-python.local"
if not defined GO1_PY set "GO1_PY=python"
if not "%~1"=="" goto cli
for %%I in ("%GO1_PY%") do set "GO1_GUI=%%~dpIpythonw.exe"
if not exist "%GO1_GUI%" goto console
start "" "%GO1_GUI%" -B -X utf8 "%~dp0go1_demo.py"
if not errorlevel 1 goto done
:console
"%GO1_PY%" -B -X utf8 "%~dp0go1_demo.py"
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo Go1 could not start. See README.md for Python and dependency setup.
    pause
)
goto end
:cli
"%GO1_PY%" -B -X utf8 "%~dp0go1_demo.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
goto end
:done
set "EXIT_CODE=0"
:end
popd
exit /b %EXIT_CODE%
