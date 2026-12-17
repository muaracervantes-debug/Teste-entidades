@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo Compilando gpu-overlap-math-probe...
echo ==========================================
cargo build --release --features desktop --bin gpu-overlap-math-probe
if errorlevel 1 (
    echo.
    echo ERRO: a compilacao falhou.
    pause
    exit /b 1
)

set "EXE=%~dp0target\release\gpu-overlap-math-probe.exe"
if not exist "%EXE%" (
    echo.
    echo ERRO: executavel nao encontrado:
    echo "%EXE%"
    pause
    exit /b 1
)

echo.
echo ==========================================
echo Comparando as politicas nas 8 iteracoes
echo ==========================================

for /L %%I in (1,1,8) do call :run_iteration %%I

echo.
echo ==========================================
echo Teste concluido.
echo ==========================================
pause
exit /b 0

:run_iteration
set "I=%~1"
if "%I%"=="4" (
    set "FILE=gpu-overlap-csr-snapshot.json"
) else (
    set "FILE=gpu-overlap-csr-snapshot-iteration-%I%.json"
)

echo.
echo ===== ITERACAO %I% =====
if not exist "%FILE%" (
    echo ARQUIVO NAO ENCONTRADO: %FILE%
    exit /b 0
)

"%EXE%" "%FILE%" 2>&1 | findstr /C:"Snapshot:" /C:"ROUNDING_POLICY"
exit /b 0
