#!/usr/bin/env bash
# openai-whisper (PyTorch) on a GTX 16xx / MX card, Linux.
# Without the file, whisper's default (fp16 on CUDA) gives a transcript of "!!!!!!!!" on these cards.
export CUDNN_ERRATA_JSON_FILE="/path/to/gtx16-fp16-fix/errata_gtx16xx_cudnn91002.json"
whisper "$@"                       # e.g.  bash openai-whisper.sh audio.wav --model small

# Speed note from our GTX 1660 SUPER (small model, 84 s of speech): fp32 was still the fastest setting
# (2.8 s, against 7.0 s for fp16 with the file), and fp32 needs no file at all:
#   whisper audio.wav --model small --fp16 False
# The file is for code that cannot switch fp16 off, and for keeping the weights in fp16 to save memory.
# (We tested the Python API, model.transcribe(fp16=True/False); the command line itself was not run.)
