@echo off
rem Builds the oracle and our code with MSVC, makes the tiny models, runs the
rem reader check, A1 and A2, prints the table. Exit code 1 on any difference.
rem CPU only, this PC only. No real model.
setlocal
cd /d "%~dp0.."
call "C:\Program Files\Microsoft Visual Studio\18\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 2
set PY=python
if not exist build mkdir build

echo == build
"%PY%" -X utf8 oracle\make_oracle.py <nul || exit /b 2
call oracle\build_oracle.cmd >build\oracle.log 2>&1 || (type build\oracle.log & exit /b 2)
for %%T in (tests\test_ops tests\test_bind tests\test_step tools\dq_inspect) do (
  cl /nologo /std:c++20 /O2 /EHsc /fp:precise /W4 /utf-8 /I oracle %%T.cpp /Fo:build\ /Fe:build\%%~nT.exe build\oracle.lib || exit /b 2
)

for %%T in (tools\dq_compare tests\test_overlay) do (
  cl /nologo /std:c++20 /O2 /EHsc /fp:precise /W4 /utf-8 %%T.cpp /Fo:build\ /Fe:build\%%~nT.exe || exit /b 2
)

echo == tiny models
"%PY%" -X utf8 tools\make_tiny.py build\tiny <nul || exit /b 2

echo == tests
"%PY%" -X utf8 tests\run_tests.py build <nul
exit /b %errorlevel%
