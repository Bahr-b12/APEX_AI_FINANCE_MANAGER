@echo off
setlocal EnableExtensions
pushd "%~dp0" || exit /b 1
echo.
echo   Stopping APEX ML...

rem Docker stack (keeps the Postgres volume; use "docker compose down -v" to delete it too).
where docker >nul 2>&1
if not errorlevel 1 (
    docker info >nul 2>&1
    if not errorlevel 1 docker compose down
)

rem Local mode windows opened by Start.bat.
taskkill /fi "WINDOWTITLE eq APEX ML - API*" /t /f >nul 2>&1
taskkill /fi "WINDOWTITLE eq APEX ML - Dashboard*" /t /f >nul 2>&1

rem Anything still listening on the local ports, if it is Python (API) or Node (dashboard).
for %%T in (8000 5173) do call :free_port %%T

echo   Done.
popd
if not defined APEX_NO_BROWSER ping -n 4 127.0.0.1 >nul
exit /b 0

:free_port
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /r /c:"127.0.0.1:%1 .*LISTENING" /c:"0.0.0.0:%1 .*LISTENING"') do (
    for /f "tokens=1" %%N in ('tasklist /fi "pid eq %%P" /nh') do (
        if /i "%%N"=="python.exe" taskkill /pid %%P /t /f >nul 2>&1
        if /i "%%N"=="node.exe" taskkill /pid %%P /t /f >nul 2>&1
    )
)
exit /b 0
