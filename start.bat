@echo off
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
set WEIGHTS=osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth

if exist %PY% goto libs
echo First run: creating the Python environment...
py -3.12 -m venv .venv || goto error

:libs
%PY% -c "import fastapi, uvicorn, torch, rfdetr, trackers, multipart" 2>nul && goto weights
echo First run: installing libraries. This takes several minutes...
%PY% -m pip install -r requirements.txt || goto error

:weights
if exist models\osnet_ain_safe.pt goto screen
echo First run: downloading model weights...
%PY% -c "from huggingface_hub import hf_hub_download as d; d('kaiyangzhou/osnet', '%WEIGHTS%', local_dir='models')" || goto error
%PY% scripts\convert_weights.py || goto error

:screen
echo Preparing the screen...
pushd frontend
if not exist node_modules call npm ci || goto error
call npm run build || goto error
popd

echo.
echo Re-ID Workbench: http://127.0.0.1:8000
echo Keep this window open. Close it to stop the app.
start "" /b cmd /c "timeout /t 5 >nul & start http://127.0.0.1:8000"
%PY% -m uvicorn reid.serve:app
pause
exit /b

:error
echo.
echo Something failed. Read the message above.
pause
exit /b 1
