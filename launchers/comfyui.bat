@echo off
rem ComfyUI (Windows portable build) on a GTX 16xx / MX card with the cuDNN errata file.
rem NOT TESTED ON WINDOWS. Edit the path below, save this file in the ComfyUI_windows_portable folder
rem (next to run_nvidia_gpu.bat) and start ComfyUI with it instead.
rem
rem Before using it, check from the same folder that the file applies to the bundled PyTorch (needs cuDNN 9.10.2 = 91002):
rem   python_embeded\python.exe C:\path\to\gtx16-fp16-fix\repro_fp16_conv_nan.py
rem
rem ComfyUI runs these cards in fp32 by default, so the file changes nothing until you add fp16 options
rem (--fp16-vae, --force-fp16, --fast autotune: see comfyui.sh and the README for what each one costs).

set "CUDNN_ERRATA_JSON_FILE=C:\path\to\gtx16-fp16-fix\errata_gtx16xx_cudnn91002.json"

.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build %*
pause
