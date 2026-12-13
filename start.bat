@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\python.exe
    echo Please create it first: python -m venv .venv ^&^& .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
    pause
    exit /b 1
)

if not exist "config.yaml" (
    if exist "config.example.yaml" (
        copy /Y "config.example.yaml" "config.yaml" >nul
    )
)

rem Start Ollama server in background if port 11434 is not already listening
netstat -ano | findstr ":11434 " | findstr "LISTENING" >nul
if errorlevel 1 (
    where ollama >nul 2>&1
    if not errorlevel 1 (
        echo Starting Ollama in background...
        start "" /MIN cmd /c "ollama serve"
        timeout /t 2 /nobreak >nul
    )
)

echo Starting Personal AI Assistant at http://127.0.0.1:8000 ...
echo Keep this window open while using the assistant. Press Ctrl+C to stop.

rem Open browser after 2 seconds so FastAPI is ready
start "" /MIN cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"

".venv\Scripts\python.exe" -m assistant.main serve
if errorlevel 1 (
    echo.
    echo [ERROR] Server stopped unexpectedly.
    pause
)
