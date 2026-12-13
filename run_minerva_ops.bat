@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\minerva-ops.exe" (
    echo [안내] 가상환경이 설치되어 있지 않습니다. 먼저 설치를 진행해 주세요:
    echo   python -m venv .venv
    echo   .\.venv\Scripts\pip.exe install -e ".[dev]"
    pause
    exit /b 1
)

echo ========================================================
echo   Minerva Notion Ops - AX 운영 콘솔 실행 중...
echo   브라우저가 자동으로 열립니다 (http://127.0.0.1:8000)
echo   종료하려면 이 창을 닫거나 Ctrl+C 를 누르세요.
echo ========================================================
.\.venv\Scripts\minerva-ops.exe console-ui --open
pause
