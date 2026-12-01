r"""diffusers in fp16 on a GTX 16xx / MX card with the cuDNN errata file. NOT TESTED by us: we tested plain PyTorch
layers, ComfyUI's model code and openai-whisper. Set the variable in the shell before starting Python:

    Linux:           CUDNN_ERRATA_JSON_FILE=/path/to/gtx16-fp16-fix/errata_gtx16xx_cudnn91002.json python diffusers_example.py
    Windows (cmd):   set CUDNN_ERRATA_JSON_FILE=C:\path\to\gtx16-fp16-fix\errata_gtx16xx_cudnn91002.json
                     python diffusers_example.py

Expect correct pictures and lower memory, not more speed: on our card fp16 linear layers and attention stay slow
(a separate cuBLAS problem, see the README), so fp32 (torch_dtype=torch.float32) may well be faster if it fits.
The original SDXL 1.0 VAE can overflow in fp16 on any GPU; that is a different problem, not fixed by this file.
"""
import os
import sys

if not os.environ.get("CUDNN_ERRATA_JSON_FILE"):
    sys.exit("Set CUDNN_ERRATA_JSON_FILE first (see the top of this file).")

import torch
from diffusers import StableDiffusionPipeline

torch.backends.cudnn.benchmark = True      # full fp16 speed on some layer sizes; the first picture of a size is slower

MODEL = "path/or/hub-id/of/a/stable-diffusion-1.5/model"
pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")
image = pipe("a photo of a red fox sitting in a snowy forest", num_inference_steps=20).images[0]
image.save("fox.png")
