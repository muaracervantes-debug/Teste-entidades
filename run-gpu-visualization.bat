@echo off
title Collision Lab - GPU-2 Visualization

cd /d "%~dp0"

where cargo >nul 2>&1
if errorlevel 1 (
    echo ERRO: Cargo nao encontrado. Instale o Rust.
    pause
    exit /b 1
)

set POPULATION=100000
if not "%~1"=="" set POPULATION=%~1
set RESULTS_PATH=gpu-visualization-results.json
if not "%~2"=="" set RESULTS_PATH=%~2

echo ========================================
echo   COLLISION LAB - GPU-2 VISUALIZATION
echo ========================================
echo Entidades: %POPULATION%
echo.
echo Controles: ESPACO pausa/retoma; ESC fecha.
echo A simulacao e a renderizacao permanecem na GPU.
echo JSON de resultados: %RESULTS_PATH%
echo.

cargo run --release --features desktop --bin gpu-visualization -- %POPULATION% %RESULTS_PATH%

if errorlevel 1 (
    echo.
    echo ERRO: GPU-2 terminou com falha. Codigo: %errorlevel%
    echo.
    pause
    exit /b 1
)

echo.
echo GPU-2 encerrou sem retornar erro.
pause
