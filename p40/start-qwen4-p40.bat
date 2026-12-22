@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "STRATA_ENGINE_STALL_S=0"
title Strata - AtomicChat Qwen4 Uncensored Q4_K_M (4x P40 fork)

for %%I in ("%~dp0..\..") do set "STRATA_ROOT=%%~fI"
set "TERMINAL=%STRATA_ROOT%\app\terminal"
set "PYTHON=%TERMINAL%\.venv\Scripts\python.exe"
set "CONFIG=%~dp0strata-qwen4-p40.json"
set "ENGINE=%STRATA_ROOT%\out\engine-p40\strata.exe"
set "OPEN_FLAG=--open"
if /i "%~1"=="--no-browser" set "OPEN_FLAG="
if not defined STRATA_PORT set "STRATA_PORT=8080"

if not exist "%PYTHON%" goto missing_python
if not exist "%CONFIG%" goto missing_config
if not exist "%ENGINE%" goto missing_engine

"%PYTHON%" -B "%TERMINAL%\serve\server.py" --engine strata --config "%CONFIG%" --host 127.0.0.1 --port "%STRATA_PORT%" %OPEN_FLAG%
set "RESULT=%ERRORLEVEL%"
goto finish

:missing_python
echo Python di Strata non trovato in "%PYTHON%".
goto failed

:missing_config
echo Configurazione modello non trovata in "%CONFIG%".
goto failed

:missing_engine
echo Engine non trovato in "%ENGINE%".
goto failed

:failed
set "RESULT=1"

:finish
if not "%RESULT%"=="0" if defined OPEN_FLAG pause
exit /b %RESULT%
