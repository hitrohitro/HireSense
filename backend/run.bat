@echo off
echo Starting HireSense Backend...
echo.
echo Activating virtual environment...
call venv\Scripts\activate.bat

echo.
echo Installing dependencies (if needed)...
pip install -q flask werkzeug

echo.
echo Starting Flask server on http://localhost:5000
echo.
echo Press Ctrl+C to stop the server
echo.
python main.py
