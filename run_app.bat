@echo off
echo Starting RAG Application...
echo Using command: python -m streamlit run streamlit_app.py --server.fileWatcherType none

echo Adding Poppler to PATH...
set "PATH=%~dp0poppler\poppler-24.08.0\Library\bin;%PATH%"

if exist "%~dp0.venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call "%~dp0.venv\Scripts\activate.bat"
) else (
    echo Virtual environment not found. Please run: python -m venv .venv
    pause
    exit /b 1
)

python -m streamlit run streamlit_app.py --server.fileWatcherType none

pause
