@echo off
rem Opens the panel of the Demiurge: http://127.0.0.1:8210
title Demiurgo (feche para desligar)
cd /d "%~dp0"
start "" /b cmd /c "timeout /t 3 >nul & start http://127.0.0.1:8210/"
py -3 -B -u panel\server.py 8210 || python -B -u panel\server.py 8210 || pause
