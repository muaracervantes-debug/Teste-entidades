@echo off
setlocal
cd /d "%~dp0"
set "OUTPUT=%~1"
if "%OUTPUT%"=="" set "OUTPUT=gpu-broadphase-results.json"
cargo run --release --features desktop --bin gpu-broadphase -- "%OUTPUT%"
if errorlevel 1 (
    echo.
    echo GPU-3A broadphase falhou. Verifique a mensagem acima.
    pause
    exit /b 1
)
echo.
echo Resultado salvo em: %OUTPUT%
pause
