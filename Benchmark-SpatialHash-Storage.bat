@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo SpatialHash - estudo de estrategias de armazenamento
echo ============================================
echo.

cargo run --release --bin spatial_hash_storage_study -- "spatial-hash-storage-study.json"
if errorlevel 1 (
    echo.
    echo [ERRO] O estudo falhou. Codigo: %errorlevel%
    pause
    exit /b %errorlevel%
)

echo.
powershell -NoProfile -ExecutionPolicy Bypass -Command "$p = Get-Content -Raw 'spatial-hash-storage-study.json' | ConvertFrom-Json; if ($p.format_version -ne 2 -or $p.case_count -ne 45 -or $p.results.Count -ne 45 -or @($p.results | Where-Object { $_.matches_reference -ne $true -or $_.repetitions -ne 15 -or $_.timing.samples_ms.Count -ne 15 }).Count -ne 0) { throw 'JSON invalido, quantidade de casos/repeticoes incorreta ou divergencia da referencia.' }"
if errorlevel 1 (
    echo [ERRO] O arquivo JSON nao passou na validacao.
    pause
    exit /b 1
)

echo Estudo concluido e validado: spatial-hash-storage-study.json
pause
