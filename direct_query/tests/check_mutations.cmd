@echo off
rem Breaks copies of our code on purpose: every break must be seen by A2.
rem Run tests\run_all.cmd first.
setlocal
cd /d "%~dp0.."
call "C:\Program Files\Microsoft Visual Studio\18\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul
python -X utf8 tests\check_mutations.py <nul
exit /b %errorlevel%
