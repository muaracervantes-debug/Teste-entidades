@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ================================================
echo Collision Lab - Auditoria GPU-3C (CSR)
echo ================================================
echo.
echo Este teste executa a auditoria CPU/GPU com 100.000 entidades.
echo O resultado sera salvo em:
echo   gpu-overlap-csr-audit.json
echo.

where cargo >nul 2>nul
if errorlevel 1 (
    echo ERRO: Cargo nao foi encontrado. Instale o Rust pelo rustup e abra um novo terminal.
    pause
    exit /b 1
)

echo Compilando e executando a auditoria...
echo.
cargo run --release --features desktop --bin gpu-overlap-csr-audit
set "RESULT=%ERRORLEVEL%"

echo.
if not "%RESULT%"=="0" (
    echo FALHA: a auditoria terminou com codigo %RESULT%.
    echo Verifique as mensagens acima.
) else (
    echo Auditoria concluida.
    if exist "gpu-overlap-csr-audit.json" (
        echo JSON gerado: "%CD%\gpu-overlap-csr-audit.json"
    ) else (
        echo AVISO: o JSON esperado nao foi encontrado.
        set "RESULT=2"
    )
    if exist "gpu-overlap-csr-snapshot.json" (
        echo.
        echo Executando probe com o snapshot exato da auditoria...
        cargo run --release --features desktop --bin gpu-overlap-math-probe -- gpu-overlap-csr-snapshot.json
        set "RESULT=!ERRORLEVEL!"
    ) else (
        echo ERRO: snapshot matematico nao foi gerado.
        set "RESULT=3"
    )
)

echo.
pause
exit /b %RESULT%
