@echo off
setlocal
title Collision Lab - SpatialHash Study
cd /d "%~dp0"
where cargo >nul 2>nul
if errorlevel 1 (
    echo [ERRO] Rust/Cargo nao encontrado no PATH.
    pause
    exit /b 1
)
if exist "spatial-hash-study.json" del /q "spatial-hash-study.json"
cargo run --release -- --spatial-hash-study "spatial-hash-study.json"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" goto error
powershell -NoProfile -ExecutionPolicy Bypass -Command "$r = Get-Content -Raw -LiteralPath 'spatial-hash-study.json' | ConvertFrom-Json; if ($r.format_version -ne 1 -or $r.results.Count -ne 60) { Write-Error 'Relatorio invalido: esperado format_version 1 e 60 casos.'; exit 1 }"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" goto error
echo.
echo [OK] Estudo SpatialHash concluido: spatial-hash-study.json
goto finish
:error
echo.
echo [ERRO] O estudo falhou. Codigo: %RESULT%
:finish
echo.
pause
exit /b %RESULT%
