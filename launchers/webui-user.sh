# AUTOMATIC1111 stable-diffusion-webui or Forge, Linux: add this line to webui-user.sh.
# NOT TESTED by us with either tool.
export CUDNN_ERRATA_JSON_FILE="/path/to/gtx16-fp16-fix/errata_gtx16xx_cudnn91002.json"

# Before using it, check with the webui's own Python that the file applies (it needs cuDNN 9.10.2 = 91002; these tools often
# install an older PyTorch with another cuDNN, and then the file is silently ignored):
#   venv/bin/python /path/to/gtx16-fp16-fix/repro_fp16_conv_nan.py
#
# GTX 16xx users usually run A1111 in full precision (switches such as --no-half). With the file you can try
# without them; compare the pictures and the speed. On our card fp16 was only faster than fp32 once the separate
# cuBLAS problem was fixed as well (see the README).
