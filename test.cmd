@echo off
cd /d "%~dp0"
set "MODEL=C:\strata-data\models\qwen4-35b-a3b"
HyperLLM.exe "%MODEL%\trunk40-GSQ-RCO-IQ3_XXS.gguf" "%MODEL%\Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf" "%MODEL%\expert-profile-40x256.bin" < prompt.txt
