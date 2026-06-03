@echo off
echo ============================================
echo  CardioVision ECG v3.0 - UNIMAGDALENA
echo  Machine Learning - Proyecto 3
echo  CNN + SVM - Clasificacion de Arritmias
echo ============================================
echo.

REM Verificar Python 3.11
py -3.11 --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python 3.11 no encontrado.
    echo Instala Python 3.11.x desde https://python.org
    echo NOTA: Python 3.14 NO es compatible con TensorFlow.
    pause
    exit /b 1
)

echo Python 3.11 encontrado.
echo Verificando e instalando dependencias...
py -3.11 -m pip install -q -r requirements.txt

echo.
echo Iniciando CardioVision ECG...
echo.
py -3.11 app.py

pause
