@echo off
cd /d "%~dp0"

if not exist "best.pt" (
    if exist "C:\Users\sinch\.gemini\antigravity\brain\f43dab63-ecca-4be2-b923-03398739ea8f\.user_uploaded\media_1796717419870_7eca495a.pt" (
        echo Copying best.pt into project folder...
        copy "C:\Users\sinch\.gemini\antigravity\brain\f43dab63-ecca-4be2-b923-03398739ea8f\.user_uploaded\media_1796717419870_7eca495a.pt" "best.pt" >nul
    )
)

python -c "import streamlit, ultralytics, cv2, PIL, numpy, pandas" >nul 2>&1
if errorlevel 1 (
    echo Installing required Python packages...
    python -m pip install -r requirements.txt
)

echo Starting AI Ambulance Traffic Management Dashboard...
python -m streamlit run app.py
pause
