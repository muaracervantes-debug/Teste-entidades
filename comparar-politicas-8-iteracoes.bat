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
echo Os logs completos serao salvos em arquivos .log
echo ==========================================

for /L %%I in (1,1,8) do call :run_iteration %%I

echo.
echo ==========================================
echo Teste concluido.
echo Logs: gpu-overlap-math-probe-iteration-1.log ate -8.log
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
set "LOG=gpu-overlap-math-probe-iteration-%I%.log"

echo.
echo ===== ITERACAO %I% =====
if not exist "%FILE%" (
    echo ARQUIVO NAO ENCONTRADO: %FILE%
    exit /b 0
)

"%EXE%" "%FILE%" > "%LOG%" 2>&1
set "PROBE_EXIT=%ERRORLEVEL%"

findstr /C:"Snapshot:" /C:"ROUNDING_POLICY" "%LOG%"
if errorlevel 1 (
    echo Nao foram encontradas linhas de resumo. Saida completa:
    type "%LOG%"
)
if not "%PROBE_EXIT%"=="0" (
    echo ERRO: o probe terminou com codigo %PROBE_EXIT%. Consulte %LOG%.
)
exit /b 0
