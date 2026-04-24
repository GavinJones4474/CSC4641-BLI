@echo off
:: =============================================================================
:: BLI Project - Auto Launcher
:: =============================================================================
:: PURPOSE:
::   Single-click script to install all dependencies and launch the BLI app.
::   The user does not need to configure anything.
::   Just double-click this file.
::
:: REQUIREMENTS:
::   - Python 3.x must be installed (any distribution)
::   - Internet connection (first run only, to install packages)
::
:: WHAT THIS DOES:
::   1. Installs all required Python packages from requirements.txt
::   2. Launches the Streamlit web app
::   3. Opens the app in your default browser at http://localhost:8501
:: =============================================================================

echo.
echo ============================================
echo  BLI - Bathroom Line Index
echo  Starting up...
echo ============================================
echo.

:: Step 1 - Install dependencies silently
echo Installing dependencies (first run may take a minute)...
python -m pip install -r requirements.txt --quiet
echo Done.
echo.

:: Step 2 - Launch the app
echo Launching BLI app...
echo Browser will open at http://localhost:8501
echo.
echo Press Ctrl+C in this window to stop the app.
echo.

python -m streamlit run app_nlp.py --server.headless false

pause
