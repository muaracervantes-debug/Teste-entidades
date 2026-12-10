@echo off
title Collision Lab - GPU-1 Movement Benchmark

cd /d "%~dp0"

echo ========================================
echo   COLLISION LAB - GPU-1 MOVEMENT TEST
echo ========================================
echo.

where cargo >nul 2>&1
if errorlevel 1 (
    echo ERRO: Cargo nao encontrado. Instale o Rust.
    pause
    exit /b 1
)

echo Executando benchmark GPU...
echo Populacoes: 1k, 10k, 50k e 100k
echo Saida: gpu-movement-results.json
echo.

cargo run --release --features desktop --bin gpu-movement

if errorlevel 1 (
    echo.
    echo ========================================
    echo ERRO: O benchmark GPU falhou.
    echo Verifique as mensagens acima.
    echo ========================================
    pause
    exit /b 1
)

echo.
echo ========================================
echo SUCESSO: Benchmark concluido.
echo Resultado: gpu-movement-results.json
echo ========================================
echo.
pause
