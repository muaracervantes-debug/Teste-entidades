@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo Compilando os probes de matematica e divisao...
echo ==========================================
cargo build --release --features desktop --bin gpu-overlap-math-probe --bin gpu-overlap-division-probe
if errorlevel 1 (
    echo.
    echo ERRO: a compilacao falhou.
    pause
    exit /b 1
)

set "EXE=%~dp0target\release\gpu-overlap-math-probe.exe"
set "DIVISION_EXE=%~dp0target\release\gpu-overlap-division-probe.exe"
if not exist "%EXE%" (
    echo.
    echo ERRO: executavel nao encontrado:
    echo "%EXE%"
    pause
    exit /b 1
)
if not exist "%DIVISION_EXE%" (
    echo.
    echo ERRO: executavel de divisao nao encontrado:
    echo "%DIVISION_EXE%"
    pause
    exit /b 1
)

set "COMBINED=gpu-overlap-math-probe-all-iterations.log"
set "DIVISION_COMBINED=gpu-overlap-division-probe-all-iterations.log"
if exist "%DIVISION_COMBINED%" del "%DIVISION_COMBINED%"
> "%DIVISION_COMBINED%" echo LOG UNIFICADO - GPU OVERLAP DIVISION PROBE
if exist "%COMBINED%" del "%COMBINED%"
> "%COMBINED%" echo ==========================================
>> "%COMBINED%" echo LOG UNIFICADO - GPU OVERLAP MATH PROBE
>> "%COMBINED%" echo ==========================================

echo.
echo ==========================================
echo Comparando as politicas nas 8 iteracoes
echo Serão criados 8 logs individuais e 1 log unificado.
echo ==========================================

for /L %%I in (1,1,8) do call :run_iteration %%I

echo.
echo ==========================================
echo Teste concluido.
echo Logs individuais de matematica: gpu-overlap-math-probe-iteration-1.log ate -8.log
echo Log unificado de matematica: %COMBINED%
echo Logs individuais de divisao: gpu-overlap-division-probe-iteration-1.log ate -8.log
echo Log unificado de divisao: %DIVISION_COMBINED%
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
set "DIVISION_LOG=gpu-overlap-division-probe-iteration-%I%.log"

echo.
echo ===== ITERACAO %I% =====
>> "%COMBINED%" echo.
>> "%COMBINED%" echo ==================================================
>> "%COMBINED%" echo ITERACAO %I% - ENTRADA: %FILE%
>> "%COMBINED%" echo ==================================================
>> "%DIVISION_COMBINED%" echo.
>> "%DIVISION_COMBINED%" echo ===== ITERACAO %I% - ENTRADA: %FILE% =====

if not exist "%FILE%" (
    echo ARQUIVO NAO ENCONTRADO: %FILE%
    >> "%COMBINED%" echo ARQUIVO NAO ENCONTRADO: %FILE%
    exit /b 0
)

"%EXE%" "%FILE%" > "%LOG%" 2>&1
set "PROBE_EXIT=%ERRORLEVEL%"

type "%LOG%" >> "%COMBINED%"
findstr /C:"Snapshot:" /C:"ROUNDING_POLICY" "%LOG%"
if errorlevel 1 (
    echo Nao foram encontradas linhas de resumo. Saida completa:
    type "%LOG%"
)
if not "%PROBE_EXIT%"=="0" (
    echo ERRO: o probe de matematica terminou com codigo %PROBE_EXIT%. Consulte %LOG%.
    >> "%COMBINED%" echo PROBE EXIT CODE: %PROBE_EXIT%
)

"%DIVISION_EXE%" "%FILE%" > "%DIVISION_LOG%" 2>&1
set "DIVISION_EXIT=%ERRORLEVEL%"
type "%DIVISION_LOG%" >> "%DIVISION_COMBINED%"
findstr /C:"DIVISION_PROBE" /C:"DIVISION_CANDIDATE" "%DIVISION_LOG%"
if not "%DIVISION_EXIT%"=="0" (
    echo ERRO: o probe de divisao terminou com codigo %DIVISION_EXIT%. Consulte %DIVISION_LOG%.
    >> "%DIVISION_COMBINED%" echo PROBE EXIT CODE: %DIVISION_EXIT%
)
exit /b 0
