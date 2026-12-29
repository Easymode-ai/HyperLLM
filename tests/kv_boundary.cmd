@echo off
rem tests\kv_boundary.cmd [output.exe]
cd /d "%~dp0.."
if not exist trace mkdir trace
set "OUT=%~1"
if "%OUT%"=="" set "OUT=trace\kv_boundary.exe"
if not defined VSCMD_VER call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PATH=%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
nvcc -arch=sm_86 -O3 -std=c++17 -Xcompiler=/arch:AVX2,/EHsc,/Zc:preprocessor,/wd4819 -o "%OUT%" tests\kv_boundary.cu cuda.lib || exit /b 3
