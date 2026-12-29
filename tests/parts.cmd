@echo off
rem tests\parts.cmd [output.exe]
cd /d "%~dp0.."
set "OUT=%~1"
if "%OUT%"=="" set "OUT=trace\parts.exe"
if not defined VSCMD_VER call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PATH=%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
node tests\variants.js || exit /b 2
nvcc -arch=sm_86 -O3 -std=c++17 -Xcompiler=/arch:AVX2,/EHsc,/Zc:preprocessor,/wd4819 -o "%OUT%" tests\parts.cu cuda.lib || exit /b 3
