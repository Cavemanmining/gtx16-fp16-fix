@echo off
rem openai-whisper (PyTorch) on a GTX 16xx / MX card, Windows. NOT TESTED ON WINDOWS.
rem Without the file, whisper's default (fp16 on CUDA) gives a transcript of "!!!!!!!!" on these cards.
rem Usage: openai-whisper.bat audio.wav --model small
rem Faster on our card and needs no file: whisper audio.wav --model small --fp16 False

set CUDNN_ERRATA_JSON_FILE=C:\path\to\gtx16-fp16-fix\errata_gtx16xx_cudnn91002.json
whisper %*
