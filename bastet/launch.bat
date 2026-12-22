@echo off
setlocal
cd /d "%~dp0"

if not exist ".laconic\scratch" mkdir ".laconic\scratch" >nul 2>&1

if not exist "..\bin\basalt.exe" (
    echo [Bastet Engine] Building basalt.exe...
    call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >".laconic\scratch\build.log" 2>&1
    if errorlevel 1 goto :fail
    cmake --build "..\build" --target basalt >>".laconic\scratch\build.log" 2>&1
    if errorlevel 1 goto :fail
)

set "PY=..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

netstat -ano | findstr /R /C:":8787 .*LISTENING" >nul 2>&1
if errorlevel 1 (
    start "Bastet Engine Studio" /min "%PY%" "ui\studio.py"
    powershell -NoProfile -Command "$deadline = (Get-Date).AddSeconds(6); while ((Get-Date) -lt $deadline) { try { $c = New-Object Net.Sockets.TcpClient('127.0.0.1', 8787); $c.Close(); exit 0 } catch { Start-Sleep -Milliseconds 150 } }; exit 1"
    if errorlevel 1 goto :fail_server
)

if not defined BASTET_NO_BROWSER if not defined MISTERAL_NO_BROWSER (
    start "" "http://127.0.0.1:8787"
)
exit /b 0

:fail
set "EC=%errorlevel%"
echo [Bastet Engine] Build failed (exit %EC%). Tail of .laconic\scratch\build.log:
if exist ".laconic\scratch\build.log" (
    powershell -NoProfile -Command "Get-Content '.laconic\scratch\build.log' -Tail 25"
)
exit /b %EC%

:fail_server
set "EC=%errorlevel%"
echo [Bastet Engine] Control Studio failed to start on http://127.0.0.1:8787.
exit /b %EC%
