@echo off
cd /d "%~dp0"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PATH=%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
cl /nologo /O2 /std:c++17 /EHsc info.cpp || exit /b 1
info.exe C:\strata-data\models\qwen4-35b-a3b\trunk40-GSQ-RCO-IQ3_XXS.gguf C:\strata-data\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf C:\strata-data\packs\qwen4-35b-a3b-gsq-rco-iq3_xxs\Qwen4-35B-A3B-dmtp-Q8_0.gguf > layout.txt
