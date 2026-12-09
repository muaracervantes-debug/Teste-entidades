@echo off
setlocal
title Collision Lab - Broadphase Benchmark
cd /d "%~dp0"

where cargo >nul 2>nul
if errorlevel 1 (
    echo [ERRO] Rust/Cargo nao encontrado no PATH.
    pause
    exit /b 1
)

if exist "spatial-hash-study.json" del /q "spatial-hash-study.json"

echo ==========================================
echo       BROADPHASE - SPATIAL HASH STUDY
echo ==========================================
echo.
echo Testando tamanhos de celula do SpatialHash.
echo 3 cenarios, 4 populacoes e 12 tamanhos de celula.
echo O estudo pode levar alguns minutos.
echo.

cargo run --release --bin collision-lab -- --spatial-hash-study "spatial-hash-study.json"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" goto error

powershell -NoProfile -ExecutionPolicy Bypass -Command "$r = Get-Content -Raw -LiteralPath 'spatial-hash-study.json' | ConvertFrom-Json; if ($r.format_version -ne 1 -or $r.case_count -ne 144 -or $r.results.Count -ne 144) { Write-Error 'Relatorio invalido: esperado format_version 1 e 144 casos.'; exit 1 }"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" goto error

echo.
echo [OK] Broadphase concluida e validada.
echo Relatorio: %~dp0spatial-hash-study.json
goto finish

:error
echo.
echo [ERRO] O benchmark da broadphase falhou. Codigo: %RESULT%

:finish
echo.
pause
exit /b %RESULT%
