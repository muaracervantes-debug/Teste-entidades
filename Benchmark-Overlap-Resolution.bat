@echo off
setlocal
title Collision Lab - Overlap Resolution Benchmark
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
    pause
    exit /b 1
)

echo ==========================================
echo    COLLISION LAB - OVERLAP RESOLUTION
echo ==========================================
echo.
echo Executando os benchmarks de overlap resolution.
echo Populacoes: 1k, 10k, 50k e 100k agentes.
echo O processo pode levar alguns minutos.
echo.

if exist "benchmark-results.json" del /q "benchmark-results.json"

cargo run --release -- --benchmark "benchmark-results.json"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" goto error

powershell -NoProfile -ExecutionPolicy Bypass -Command "$r = Get-Content -Raw -LiteralPath 'benchmark-results.json' | ConvertFrom-Json; if ($r.format_version -ne 7 -or $r.results.Count -ne 84) { Write-Error 'Relatorio invalido: esperado format_version 7 e 84 casos.'; exit 1 }"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" goto error

echo.
echo [OK] Overlap resolution concluida e validada.
echo Relatorio: %~dp0benchmark-results.json
goto finish

:error
echo.
echo [ERRO] O benchmark falhou ou gerou um relatorio invalido.
echo Codigo de saida: %RESULT%

:finish
echo.
pause
exit /b %RESULT%
