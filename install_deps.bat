@echo off
setlocal EnableDelayedExpansion
echo Checking environment...

if exist "%~dp0.venv" (
    echo Found existing .venv.
    echo If you see import errors, the environment might be broken ^(e.g. if folder was renamed^).
    echo It is recommended to delete .venv and let this script recreate it.
    set /p del_venv="Delete existing .venv and recreate? (y/n): "
    if /i "!del_venv!"=="y" (
        echo Deleting .venv...
        rmdir /s /q "%~dp0.venv"
        if exist "%~dp0.venv" (
            echo.
            echo ❌ Failed to delete .venv. It seems to be in use.
            echo Please close any open terminals, Python scripts, or restart VS Code and try again.
            pause
            exit /b 1
        )
    )
)

if not exist "%~dp0.venv" (
    echo Creating new virtual environment...
    py -m venv .venv
)

echo Activating virtual environment...
call "%~dp0.venv\Scripts\activate.bat"

if %errorlevel% neq 0 (
    echo Failed to activate virtual environment.
    pause
    exit /b 1
)

echo Installing dependencies...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install pytesseract pdf2image

if %errorlevel% equ 0 (
    echo.
    echo ✅ Environment setup and dependencies installed successfully!
    echo You can now close this window and restart run_app.bat
) else (
    echo.
    echo ❌ Installation failed.
)
pause
