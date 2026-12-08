@echo off
setlocal
title Collision Lab - Benchmark

cd /d "%~dp0"
if errorlevel 1 (
    echo [ERRO] Nao foi possivel acessar a pasta do projeto.
    pause
    exit /b 1
)

where cargo >nul 2>nul
if errorlevel 1 (
    echo [ERRO] Rust/Cargo nao encontrado no PATH.
    echo Instale o Rust e reinicie o terminal ou o computador.
    echo Guia: https://www.rust-lang.org/tools/install
    pause
    exit /b 1
)

echo ==========================================
echo       COLLISION LAB - BENCHMARK
echo ==========================================
echo.
echo Compilando em modo release e executando
echo os testes com 1k, 10k, 50k e 100k agentes.
echo O processo pode levar alguns minutos.
echo.

cargo run --release -- --benchmark "benchmark-results.json"
set "RESULT=%ERRORLEVEL%"

echo.
if "%RESULT%"=="0" (
    echo [OK] Benchmark concluido.
    echo Relatorio: %~dp0benchmark-results.json
) else (
    echo [ERRO] O benchmark terminou com codigo %RESULT%.
    echo Verifique as mensagens acima.
)

echo.
pause
exit /b %RESULT%
