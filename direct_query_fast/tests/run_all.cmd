@echo off
setlocal
pushd "%~dp0.." || exit /b 1
if not exist build mkdir build
set "TMP=%CD%\build"
set "TEMP=%TMP%"
call "C:\Program Files\Microsoft Visual Studio\18\Professional\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
set "opts=/nologo /std:c++20 /O2 /EHsc /fp:precise /openmp /utf-8 /TP"
cl %opts% /arch:AVX2 tests\Bench.h /Fobuild\avx2.obj /Febuild\avx2.exe || exit /b 1
build\avx2.exe || exit /b 1
cl %opts% /DFAST_MATVEC_SCALAR tests\Bench.h /Fobuild\scalar.obj /Febuild\scalar.exe || exit /b 1
build\scalar.exe || exit /b 1
popd
exit /b 0
