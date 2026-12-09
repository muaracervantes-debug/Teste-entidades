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
echo Verificando e compilando o codigo-fonte mais recente
echo em modo release antes de executar o benchmark.
echo Os testes usam 1k, 10k, 50k e 100k agentes.
echo O processo pode levar alguns minutos.
echo.

rem Remove o resultado anterior para impedir que um arquivo antigo
rem seja confundido com o resultado desta execucao.
if exist "benchmark-results.json" del /q "benchmark-results.json"

cargo run --release -- --benchmark "benchmark-results.json"
set "RESULT=%ERRORLEVEL%"

if not "%RESULT%"=="0" goto error

rem Confirma que o executavel gerou o formato esperado pela branch atual.
powershell -NoProfile -ExecutionPolicy Bypass -Command "$r = Get-Content -Raw -LiteralPath 'benchmark-results.json' | ConvertFrom-Json; if ($r.format_version -ne 7) { Write-Error ('Formato inesperado: ' + $r.format_version + '. Esperado: 7.'); exit 1 }"
set "RESULT=%ERRORLEVEL%"

if not "%RESULT%"=="0" goto error

echo.
echo [OK] Benchmark concluido e validado (format_version 7).
echo Relatorio: %~dp0benchmark-results.json
goto finish

:error
echo.
echo [ERRO] O benchmark falhou ou gerou um relatorio invalido.
echo Codigo de saida: %RESULT%
echo Verifique as mensagens acima. Nenhum resultado antigo foi mantido.

:finish
echo.
pause
exit /b %RESULT%
