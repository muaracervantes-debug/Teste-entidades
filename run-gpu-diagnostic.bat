@echo off
setlocal
cd /d "%~dp0"
echo ================================================
echo Collision Lab - GPU Diagnostic ^& Audit
echo ================================================
echo.
echo Coleta adaptadores, recursos, limites, validacao WGSL,
echo buffers, compute dispatch e readback.
echo O algoritmo de colisao nao sera alterado.
echo.
where cargo >nul 2>nul
if errorlevel 1 (
  echo ERRO: Cargo nao encontrado. Instale Rust via rustup.
  pause
  exit /b 1
)
cargo run --release --features desktop --bin gpu-diagnostic -- gpu-diagnostic-complete.json
set "RESULT=%ERRORLEVEL%"
echo.
if exist "gpu-diagnostic-complete.json" (
  echo JSON salvo: "%CD%\gpu-diagnostic-complete.json"
) else (
  echo ERRO: JSON nao foi gerado.
  if "%RESULT%"=="0" set "RESULT=2"
)
if not "%RESULT%"=="0" echo Diagnostico falhou. Envie o JSON e a saida do terminal.
if "%RESULT%"=="0" echo Diagnostico concluido. Envie gpu-diagnostic-complete.json.
echo.
pause
exit /b %RESULT%
