@echo off
cd /d "%~dp0"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc" -arch=sm_86 -O3 -std=c++17 -Xcompiler=/EHsc,/Zc:preprocessor -o pcie.exe pcie.cu
