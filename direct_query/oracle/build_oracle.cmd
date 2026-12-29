@echo off
rem Compiles the oracle objects with MSVC into build\oracle. CPU only.
rem Needs vcvars64 already loaded (tests\run_all.cmd does it).
setlocal
cd /d "%~dp0.."
if not exist build\oracle mkdir build\oracle
set R=gufo_ref\src
set M=%R%\families\qwen\qwen4exp_model
set G=oracle\gen\src\families\qwen\qwen4exp_model
cl /nologo /c /std:c++20 /O2 /EHsc /fp:precise /W2 /wd4068 /utf-8 /MP /FI oracle_force.hpp ^
 /I oracle\gen /I gufo_ref /I oracle\stubs /I oracle /Fo:build\oracle\ ^
 %G%\reference.cpp %G%\config.cpp %M%\cpu_ops.cpp %M%\ngram.cpp %M%\rope_scaling.cpp %M%\weights.cpp ^
 %R%\runtime\quant\ggml_dequant.cpp %R%\formats\gguf\cpp\gguf_reader.cpp ^
 oracle\oracle_platform.cpp oracle\oracle_api.cpp
if errorlevel 1 exit /b 1
lib /nologo /out:build\oracle.lib build\oracle\*.obj
exit /b %errorlevel%
