@echo off
setlocal EnableExtensions
title APEX ML launcher
pushd "%~dp0" || exit /b 1

rem ============================================================================
rem  APEX ML - start the whole project.
rem
rem    Start.bat            Docker if available (Airflow + Postgres + API + dashboard),
rem                         otherwise local mode (Python API + React dashboard)
rem    Start.bat docker     force the Docker stack
rem    Start.bat local      force local mode (no Airflow; runs the same pipeline code)
rem    Start.bat local train   local mode, retrain the models first (~10 min)
rem
rem  Stop everything with Stop.bat.
rem ============================================================================

set "MODE=%~1"
set "TRAIN=%~2"
if /i "%MODE%"=="train" (set "MODE=local" & set "TRAIN=train")

echo.
echo   APEX ML - Credit Risk Intelligence
echo   ----------------------------------
if not exist ".env" (
    echo   Creating .env from .env.example
    copy /y ".env.example" ".env" >nul
)

if /i "%MODE%"=="local" goto local
where docker >nul 2>&1
if errorlevel 1 (
    if /i "%MODE%"=="docker" (
        echo   [!] Docker is not installed. Install Docker Desktop: https://www.docker.com/products/docker-desktop/
        goto failed
    )
    echo   Docker not found - starting in LOCAL mode. Install Docker Desktop to run Airflow.
    goto local
)

rem ---------------------------------------------------------------- Docker mode
:docker
docker info >nul 2>&1
if not errorlevel 1 goto docker_ready
echo   Starting Docker Desktop...
if exist "%ProgramFiles%\Docker\Docker\Docker Desktop.exe" start "" "%ProgramFiles%\Docker\Docker\Docker Desktop.exe"
set /a WAITED=0
:wait_docker
ping -n 6 127.0.0.1 >nul
set /a WAITED+=5
docker info >nul 2>&1
if not errorlevel 1 goto docker_ready
if %WAITED% geq 180 (
    echo   [!] Docker did not start within 3 minutes. Open Docker Desktop and run Start.bat again.
    goto failed
)
goto wait_docker

:docker_ready
echo   Building and starting containers (the first build takes a few minutes)...
docker compose up -d --build
if errorlevel 1 goto failed

echo   Waiting for the Airflow webserver...
call :wait_url "http://localhost:8080/health" 300 || goto failed
echo   Waiting for the API...
call :wait_url "http://localhost:8000/api/health" 120 || goto failed
call :wait_url "http://localhost:3000" 120 || goto failed

echo.
docker compose ps
echo.
echo   Airflow UI      http://localhost:8080   (login airflow / airflow)
echo   Dashboard       http://localhost:3000
echo   API docs        http://localhost:8000/docs
echo.
echo   The DAG apex_credit_risk_pipeline starts automatically (about 10 minutes).
echo   Follow it in the Airflow Graph view or the dashboard's Pipeline section.
if not defined APEX_NO_BROWSER (
    start "" "http://localhost:3000"
    start "" "http://localhost:8080"
)
goto done

rem ---------------------------------------------------------------- Local mode
:local
echo   Mode: LOCAL (Python API + React dashboard, no Airflow)

where python >nul 2>&1
if errorlevel 1 (
    echo   [!] Python 3.12 is required: https://www.python.org/downloads/
    goto failed
)
where npm.cmd >nul 2>&1
if errorlevel 1 (
    echo   [!] Node.js 20+ is required: https://nodejs.org/
    goto failed
)

if exist ".venv\Scripts\python.exe" goto venv_ready
echo   Creating the Python environment (first run only, a few minutes)...
python -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install --upgrade pip -q
".venv\Scripts\python.exe" -m pip install -r requirements-dev.txt -q || goto failed
:venv_ready

if exist "frontend\node_modules\.bin\vite.cmd" goto node_ready
echo   Installing dashboard dependencies (first run only)...
pushd frontend
call npm.cmd install --no-audit --no-fund || (popd & goto failed)
popd
:node_ready

rem Warehouse: Supabase when SUPABASE_DB_URL is set in .env, otherwise a local SQLite file.
set "WAREHOUSE_URL="
set "GROQ_API_KEY="
for /f "usebackq eol=# tokens=1,* delims==" %%A in (".env") do (
    if /i "%%A"=="SUPABASE_DB_URL" set "WAREHOUSE_URL=%%B"
    if /i "%%A"=="GROQ_API_KEY" set "GROQ_API_KEY=%%B"
    if /i "%%A"=="WAREHOUSE_SCHEMA" set "WAREHOUSE_SCHEMA=%%B"
)
if defined WAREHOUSE_URL (echo   Warehouse: Supabase) else (echo   Warehouse: local SQLite file artifacts\warehouse.db)
set "PYTHONPATH=%CD%\dags;%CD%"

set "NEED_TRAIN="
if /i "%TRAIN%"=="train" set "NEED_TRAIN=1"
if not exist "artifacts\models\best_model.joblib" set "NEED_TRAIN=1"
if not defined NEED_TRAIN goto api
echo   Running the full pipeline: ingest, validate, preprocess, train 4 models, evaluate, SHAP, warehouse.
echo   This takes about 10 minutes...
".venv\Scripts\python.exe" scripts\run_pipeline_local.py || goto failed

:api
curl -s -o nul "http://127.0.0.1:8000/api/health" >nul 2>&1
if not errorlevel 1 (
    echo   API already running on port 8000.
    goto frontend
)
echo   Starting the API on http://127.0.0.1:8000 ...
start "APEX ML - API" /min cmd /k ""%CD%\.venv\Scripts\python.exe" -m uvicorn api.main:app --host 127.0.0.1 --port 8000"
call :wait_url "http://127.0.0.1:8000/api/health" 90 || goto failed

:frontend
curl -s -o nul "http://127.0.0.1:5173" >nul 2>&1
if not errorlevel 1 (
    echo   Dashboard already running on port 5173.
    goto local_ready
)
echo   Starting the dashboard on http://127.0.0.1:5173 ...
start "APEX ML - Dashboard" /min cmd /k "cd /d "%CD%\frontend" && npm.cmd run dev -- --port 5173 --strictPort"
call :wait_url "http://127.0.0.1:5173" 90 || goto failed

:local_ready
echo.
echo   Dashboard       http://127.0.0.1:5173
echo   API docs        http://127.0.0.1:8000/docs
echo.
echo   The API and dashboard run in two minimized windows. Stop them with Stop.bat.
echo   Airflow needs Docker: install Docker Desktop, then run "Start.bat docker".
if not defined APEX_NO_BROWSER start "" "http://127.0.0.1:5173"
goto done

rem ---------------------------------------------------------------- helpers
:wait_url
rem %1 = url, %2 = timeout in seconds
set /a "_left=%~2"
:wait_url_loop
curl -s -o nul -f "%~1" >nul 2>&1
if not errorlevel 1 exit /b 0
if %_left% leq 0 (
    echo   [!] %~1 did not respond in time. Check the window or "docker compose logs".
    exit /b 1
)
ping -n 4 127.0.0.1 >nul
set /a "_left-=3"
goto wait_url_loop

:failed
echo.
echo   Start-up failed. See the messages above.
popd
if not defined APEX_NO_BROWSER pause
exit /b 1

:done
popd
echo.
if not defined APEX_NO_BROWSER pause
exit /b 0
