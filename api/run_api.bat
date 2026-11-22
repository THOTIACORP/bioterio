@echo off
REM Biotério Forte - API de análise (Windows)
REM Primeira vez: cria o ambiente e instala tudo. Depois só abre a API.
chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto checkmodel

echo [1/3] Criando ambiente Python...
python -m venv .venv
if errorlevel 1 goto nopython
.venv\Scripts\python -m pip install --upgrade pip

echo [2/3] Instalando PyTorch...
where nvidia-smi >nul 2>nul
if errorlevel 1 goto torchcpu
echo        GPU NVIDIA encontrada: instalando versao com CUDA
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
goto deps
:torchcpu
echo        Sem GPU NVIDIA: instalando versao CPU - funciona, mas videos demoram mais
.venv\Scripts\python -m pip install torch torchvision

:deps
echo [3/3] Instalando dependencias da API...
.venv\Scripts\python -m pip install -r requirements.txt
if errorlevel 1 goto fail

:checkmodel
if exist "model\seg_model\best.pt" goto start
if exist "model\rodent_behavior_model\seg_model\best.pt" goto start
echo.
echo  ATENCAO: modelo nao encontrado.
echo  Extraia o rodent_behavior_model.zip, saida do notebook do Kaggle, dentro da pasta api\model
echo.

:start
start "" http://localhost:8000/demo/
.venv\Scripts\python app.py
pause
exit /b 0

:nopython
echo Instale o Python 3.10 ou mais novo em python.org e marque "Add python.exe to PATH".
pause
exit /b 1

:fail
echo A instalacao falhou. Veja a mensagem acima.
pause
exit /b 1
