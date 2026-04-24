#!/bin/bash
# =============================================================================
# BLI Project - Auto Launcher (Mac/Linux)
# =============================================================================
# PURPOSE:
#   Single-click script to install all dependencies and launch the BLI app.
#   The user does not need to configure anything.
#
# USAGE:
#   First time only -- make this script executable:
#     chmod +x run.sh
#   Then run:
#     ./run.sh
#
# REQUIREMENTS:
#   - Python 3.x must be installed
#   - Internet connection (first run only, to install packages)
# =============================================================================

echo ""
echo "============================================"
echo " BLI - Bathroom Line Index"
echo " Starting up..."
echo "============================================"
echo ""

# Step 1 - Install dependencies
echo "Installing dependencies (first run may take a minute)..."
python3 -m pip install -r requirements.txt --quiet
echo "Done."
echo ""

# Step 2 - Launch the app
echo "Launching BLI app..."
echo "Browser will open at http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop the app."
echo ""

python3 -m streamlit run app_nlp.py
