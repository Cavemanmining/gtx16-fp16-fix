@echo off
rem AUTOMATIC1111 stable-diffusion-webui or Forge, Windows: add the "set CUDNN_ERRATA_JSON_FILE" line to
rem webui-user.bat, above the line that calls webui.bat. NOT TESTED by us (neither tool, nor Windows).
rem
rem Before using it, check with the webui's own Python that the file applies (it needs cuDNN 9.10.2 = 91002; these tools
rem often install an older PyTorch with another cuDNN, and then the file is silently ignored):
rem   venv\Scripts\python.exe C:\path\to\gtx16-fp16-fix\repro_fp16_conv_nan.py
rem
rem GTX 16xx users usually run A1111 in full precision (switches such as --no-half). With the file you can try
rem without them; compare the pictures and the speed.

set CUDNN_ERRATA_JSON_FILE=C:\path\to\gtx16-fp16-fix\errata_gtx16xx_cudnn91002.json
