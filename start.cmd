@echo off
setlocal
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 goto python
uv sync --frozen --extra studio --extra recognition --extra dev
if errorlevel 1 goto fail
goto launch
:python
if exist ".venv\Scripts\python.exe" goto install
where py >nul 2>nul
if errorlevel 1 (
  python -m venv .venv
) else (
  py -3.11 -m venv .venv
)
if errorlevel 1 goto fail
:install
".venv\Scripts\python.exe" -c "import streamlit, pypdfium2, aidesign, cv2, plotly, trimesh, mapbox_earcut, rapidocr_onnxruntime" >nul 2>&1
if not errorlevel 1 goto launch
".venv\Scripts\python.exe" -m pip install -e ".[studio,recognition,dev]"
if errorlevel 1 goto fail
:launch
".venv\Scripts\python.exe" -m streamlit run studio.py --server.address 127.0.0.1 --browser.serverAddress localhost
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check Python 3.11, internet access and the error above.
pause
exit /b 1
