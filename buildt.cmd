@echo off
rem build.cmd [output.exe]
cd /d "%~dp0"
set "OUT=%~1"
if "%OUT%"=="" set "OUT=HyperLLM.exe"
if not defined VSCMD_VER call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PATH=%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
ml64 /nologo /c top.asm || exit /b 2
nvcc -arch=sm_86 -O3 -DTRACE -std=c++17 -Xcompiler=/arch:AVX2,/EHsc,/Zc:preprocessor,/wd4819 -o "%OUT%" main.cu top.obj cuda.lib || exit /b 3
