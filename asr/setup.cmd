@echo off
cd /d "%~dp0"
py -3.11 -m venv .venv || goto error
call .venv\Scripts\activate.bat || goto error
python -m pip install --upgrade pip || goto error
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126 || goto error
python -m pip install -r requirements.txt || goto error
python -m pip check || goto error
python -c "import torch,gradio,peft,librosa; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0)); print(torch.ones(1,device='cuda'))" || goto error
echo Setup successful
exit /b 0
:error
echo Setup failed. See the error above.
exit /b 1
