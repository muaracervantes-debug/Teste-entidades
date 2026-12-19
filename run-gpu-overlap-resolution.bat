@echo off
setlocal
cd /d "%~dp0"
set "OUTPUT=%~1"
if "%OUTPUT%"=="" set "OUTPUT=gpu-overlap-resolution-results.json"
set "DEBUG_OUTPUT=%~2"
if "%DEBUG_OUTPUT%"=="" set "DEBUG_OUTPUT=gpu-overlap-resolution-debug.json"
cargo run --release --features desktop --bin gpu-overlap-resolution -- "%OUTPUT%" "%DEBUG_OUTPUT%"
if not "%ERRORLEVEL%"=="0" goto :failed
echo.
echo Resultado salvo em: %OUTPUT%
echo Diagnostico, se houver divergencia: %DEBUG_OUTPUT%
pause
exit /b 0

:failed
echo.
echo GPU-3C overlap resolution falhou. O resultado pode nao ter sido gerado.
pause
exit /b 1
