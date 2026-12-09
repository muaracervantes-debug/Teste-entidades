@echo off
setlocal
title Collision Lab - SpatialHash Allocation Study
cd /d "%~dp0"

where cargo >nul 2>nul
if errorlevel 1 (
    echo [ERRO] Rust/Cargo nao encontrado no PATH.
    pause
    exit /b 1
)

if exist "spatial-hash-allocations.json" del /q "spatial-hash-allocations.json"

echo ==========================================
echo   SPATIALHASH - MEMORY ALLOCATION STUDY
echo ==========================================
echo.
echo cell_size fixo: 50
echo 3 cenarios, 4 populacoes, 5 repeticoes.
echo O estudo pode levar alguns minutos.
echo.

cargo run --release --bin spatial-hash-alloc-study -- "spatial-hash-allocations.json"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" goto error

powershell -NoProfile -ExecutionPolicy Bypass -Command "$r = Get-Content -Raw -LiteralPath 'spatial-hash-allocations.json' | ConvertFrom-Json; if ($r.format_version -ne 1 -or $r.case_count -ne 12 -or $r.results.Count -ne 12) { Write-Error 'Relatorio invalido: esperado format_version 1 e 12 casos.'; exit 1 }"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" goto error

echo.
echo [OK] Estudo de alocacoes concluido e validado.
echo Relatorio: %~dp0spatial-hash-allocations.json
goto finish

:error
echo.
echo [ERRO] O estudo de alocacoes falhou. Codigo: %RESULT%

:finish
echo.
pause
exit /b %RESULT%
