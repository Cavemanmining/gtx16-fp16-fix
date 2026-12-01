# gtx16-fp16-fix

One environment variable and one JSON file make **half-precision (fp16) convolutions correct again on GTX 16xx cards** with PyTorch and cuDNN 9.10.2. You change no code and rebuild no library.

On a GTX 1660 SUPER, fp16 convolutions return NaN with PyTorch 2.13 and cuDNN 9.10.2. That is what turns Stable Diffusion pictures black and Whisper transcripts into `!!!!!!!!`.

The file here is a cuDNN *errata* file. It tells cuDNN not to use its tensor-core convolution engines, which these cards do not have hardware for. With it, every NaN in our tests disappears, and fp16 convolutions run about 4x faster than the broken stock fp16 path on average (5x on the failing VAE layer).

**Read this before you expect a speed-up.** On these cards, fixed fp16 convolutions are still slower than fp32: about 1.5x for 3x3 layers. What the file buys you:

- correct fp16 results;
- fp16's memory saving (for example, an SDXL VAE decode in 1459 MiB instead of 2916 MiB).

What it does not buy you is speed over fp32. If your tool already runs the card in fp32 (ComfyUI does by default, as does `whisper --fp16 False`), stay there unless you need the memory.

This repository is not related to the `gtx16-fp16` package, which fixes a different, cuBLAS-side problem (credited below).

## Quick start

Before you start, check that the bug and the fix apply to you. Run the script with the same Python your tool uses (its venv or embedded Python):

```
python repro_fp16_conv_nan.py
```

Then set one variable before starting the tool.

```
# Linux shell
export CUDNN_ERRATA_JSON_FILE=/path/to/gtx16-fp16-fix/errata_gtx16xx_cudnn91002.json

# Windows cmd
set CUDNN_ERRATA_JSON_FILE=C:\path\to\gtx16-fp16-fix\errata_gtx16xx_cudnn91002.json

# Windows PowerShell
$env:CUDNN_ERRATA_JSON_FILE = "C:\path\to\gtx16-fp16-fix\errata_gtx16xx_cudnn91002.json"
```

Optional, in your own PyTorch code: `torch.backends.cudnn.benchmark = True`. It fixes the speed of two layer sizes (see the table), at the cost of a one-off search the first time each new size runs.

Ready-made lines for ComfyUI, AUTOMATIC1111 / Forge, diffusers and openai-whisper are in [`launchers/`](launchers/).

### What the check script prints

`repro_fp16_conv_nan.py` runs two fp16 convolutions twice, each time in a fresh process: once without the file and once with it. It prints NaN counts, timings against fp32, and a one-line verdict.

It uses exactly the input recipe of our verification runs. With that recipe, our card gave these results in every process:

- **Without the file:** 2,097,540 NaN (of 8,388,608) and 480,292 NaN (of 1,920,000).
- **With the file:** 0 and 0.

Its output on our GTX 1660 SUPER (2026-12-01):

```
errata file: ./errata_gtx16xx_cudnn91002.json (18 rules)
PyTorch 2.13.0+cu126, cuDNN 91002, GPU: NVIDIA GeForce GTX 1660 SUPER (compute capability 7.5)

fp16 convolution                                 run         NaN in the result   fp16 ms   fp32 ms  error vs fp32
conv2d 512->512 3x3, 128x128 (SD/SDXL VAE)       stock      2097540 of 8388608     85.39     12.42  1.0e+00   <- wrong
conv2d 512->512 3x3, 128x128 (SD/SDXL VAE)       fixed            0 of 8388608     15.71     10.40  2.9e-04
conv1d 1280->1280 k3 s2, 3000 (Whisper large)    stock       480292 of 1920000     17.51      3.12  1.0e+00   <- wrong
conv1d 1280->1280 k3 s2, 3000 (Whisper large)    fixed            0 of 1920000      3.10      3.13  2.9e-04

VERDICT: stock fp16 convolutions are wrong here, and the errata file fixes them.
Note: on our card fixed fp16 convolutions were still about 1.5x slower than fp32 for 3x3 layers. The file buys correct fp16 results (and fp16's memory saving), not a speed-up over fp32.
```

## Does it apply to me?

**Cards.** These are NVIDIA Turing chips without tensor cores:

- GTX 1630, 1650, 1650 SUPER, 1660, 1660 SUPER and 1660 Ti;
- MX450 and MX550;
- T500, T550, T600, T1000, T1200 and T2000;
- CMP 30HX.

**We tested a GTX 1660 SUPER only.** The other cards use the same TU116 / TU117 chips. Public reports describe the same fp16 convolution NaN on a GTX 1650 / T600 with cuDNN 91002 and on a GTX 1660 Ti with cuDNN 9.8 (see Credits), but we have not run this file on them.

Do not set the variable for processes that run on RTX or other tensor-core GPUs. It blocks the engines those cards are fast with. We expect that to slow them down, but have not measured it.

**cuDNN 9.10.2 only.** Every rule in the file carries the version range 91002 to 91003. On any other cuDNN version cuDNN ignores the rules, and the file silently does nothing.

We checked this. A copy of the same 18 rules with a version range that cannot match gave exactly the stock NaN counts and speed.

- **Your cuDNN version:** `python -c "import torch; print(torch.backends.cudnn.version())"` must print `91002`.
- **Where cuDNN comes from:** PyTorch wheels bring their own cuDNN, so what counts is the PyTorch build your tool installs.
- **Older stacks:** AUTOMATIC1111 and Forge installs often pin an older PyTorch with an older cuDNN.

With PyTorch 2.6.0 + cuDNN 9.1.0 on the same card we saw no NaN at all, though fp16 convolutions were just as slow (measured once). Other versions need their own engine list; see "Other cuDNN versions" below.

## The bug

- **Stable Diffusion / SDXL in fp16:** black pictures. The UNet and VAE return NaN.
- **Flux:** its VAE (`ae`) returned all NaN in fp16 as well (measured once; the Flux model itself was not run).
- **openai-whisper with `fp16=True`, its default on CUDA:** a transcript of exclamation marks.
- **Any PyTorch model in fp16 or under `torch.autocast`:** NaN after some convolution layers. In our first sweep of 546 fp16 runs, linear layers, attention, norms, softmax and activations were clean; only convolutions failed (measured once).

On our card, 11 of 28 test entries (typical layer shapes) failed in every run. The shapes came from SD/SDXL/Flux VAEs and UNets, a 3D video VAE and Whisper's front end.

A failing single layer returns about 25 % NaN. The finite remainder is garbage too: its error is 100 % of the signal. The failure is deterministic, with the same NaN count in every process.

## Root cause

**In plain words.** GTX 16 cards are Turing chips like the RTX 20 series, but without tensor cores. They report the same "compute capability 7.5" as RTX 20 cards. So NVIDIA's cuDNN library offers PyTorch convolution kernels written for tensor cores.

On these cards those kernels still run, but slowly, 5 to 8 times slower than fp32. In cuDNN 9.10.2 one of them also returns wrong numbers (NaN).

The errata file is a block list that cuDNN reads once per process. It says "never use these engines". cuDNN then picks its ordinary kernels, which are correct and about 4x faster than the broken ones on average (5x on the failing VAE layer).

**In technical words.**

- **What cuDNN offers.** For a half-precision convolution, PyTorch's default cuDNN path (the v8/v9 graph API) asks cuDNN's heuristic for a ranked list of engine configurations. For the failing 512->512 3x3 layer the list begins with engines 14, 18, 19, 16, 9 and 50. All of them carry `CUDNN_NUMERICAL_NOTE_TENSOR_CORE`. The plain or Winograd engines 34, 6 and 12 come after them. PyTorch executes **engine 14**. This comes from cuDNN's API log.
- **Why PyTorch takes it.** PyTorch filters out engines with the `TENSOR_CORE` note for fp32 data only, not for half. This is a reading of `aten/src/ATen/native/cudnn/Conv_v8.cpp` on PyTorch's main branch; the behaviour itself was measured on 2.13.
- **Engine 14 is the NaN source.** Blocking engine 14 alone removes every NaN on all 28 shapes. The heuristic then falls to the next tensor-core engines, which are correct but just as slow as stock: 4.0x slower than with the full file.
- **What the full file does.** It blocks all 10 forward and 8 backward-data engines with the tensor-core note that cuDNN 9.10.2 offered for our layer shapes (40 forward and 6 transposed shapes, each in NCHW and channels_last). With it the heuristic lands on non-tensor-core engines: 0 NaN, and about 4x faster on average over 28 test entries (5x on the failing VAE layer; two 32x32 UNet layers need `cudnn.benchmark` to be faster).
- **Control.** The same 18 rules with an impossible cuDNN version range behave exactly like no file. So the rules, not the environment variable, make the difference.
- **Which algorithm engine 14 is (inference).** Through cuDNN's legacy API, `IMPLICIT_PRECOMP_GEMM` with `CUDNN_TENSOR_OP_MATH` and fp32 accumulation gave the same NaN pattern (2,098,063 NaN). The same algorithm with `CUDNN_DEFAULT_MATH` was correct. That engine 14 is that kernel is our inference; cuDNN does not state it (measured once).
- **Why the tensor-core kernels are slow.** They run at low power: openai-whisper in stock fp16 drew 60 to 73 W at 100 % utilisation, against 130 W in fp32. That fits tensor-core instructions being executed without tensor-core hardware. NVIDIA has not documented how these chips run them.
- **The mechanism is standard.** The errata file is a documented cuDNN frontend feature. NVIDIA's release notes recommend it for blocking engines that give wrong results, and PyTorch reads `CUDNN_ERRATA_JSON_FILE` in its convolution path.

## Before / after (one GTX 1660 SUPER, stock clocks)

"Evidence" says how much each row rests on:

- **reproduced:** measured by our first lane, then re-measured with new code by a second, skeptical lane that pre-registered its pass/fail rules. The numbers shown are the second lane's.
- **one lane:** measured once, by the second lane only; the number of processes is stated.

Times are medians of synchronised calls; "+-" is the standard deviation over processes.

| what (fp16 unless noted) | without the file | with the file | fp32, for reference | evidence |
|---|---|---|---|---|
| conv2d 512->512 3x3, 128x128 (VAE mid block) | **2,097,540 of 8,388,608 NaN**, 81.4 +- 0.3 ms | **0 NaN**, 16.0 +- 0.5 ms | 10.5 to 10.9 ms | reproduced, 5 processes each |
| conv2d 512->512 3x3, 256x256 | 8,388,937 NaN, 317.8 ms | 0 NaN, 63.4 ms | 41.7 ms | reproduced, 5 processes |
| conv2d 640->640 3x3, 64x64 (UNet) | 654,491 NaN, 34.1 ms | 0 NaN, 6.5 ms | 4.1 ms | reproduced, 5 processes |
| conv2d 1280->1280 3x3, 32x32 (UNet) | 327,582 NaN, 35.0 ms | 0 NaN, **44.0 ms (slower)**; 6.4 ms with `cudnn.benchmark` | 4.5 ms | reproduced; benchmark row 1 process in each lane |
| conv2d 2560->1280 3x3, 32x32 (UNet) | 328,681 NaN, 68.6 ms | 0 NaN, **84.0 ms (slower)**; 13.0 ms with `cudnn.benchmark` | 9.2 to 9.5 ms | as above |
| conv1d 1280->1280 k3 stride 2, 3000 frames (Whisper large front end) | 480,292 NaN, 17.7 ms | 0 NaN, 3.25 ms | 3.2 ms | reproduced, 5 processes |
| 28 test entries: VAEs, UNets, 3D VAE, Whisper, a transposed conv, the PyTorch #58123 repro | NaN in 11 of 28 | NaN in 0 of 28; 4.0x faster than stock (geometric mean) | | reproduced (first lane: NaN in 10 of its 30 tests), 3 processes per setting |
| fp32 convolutions | | 0.97x to 1.05x the time without the file (no effect within the noise) | | reproduced, 6 shapes x 5 processes |
| SDXL VAE decode, 1024x1024, full frame (the VAE inside one community SDXL checkpoint) | **100 % NaN (black)**, 11.2 s | **0 NaN, PSNR 70.5 dB** vs the fp32 decode, 2.92 s, **1459 MiB** | 1.83 s, 2916 MiB | reproduced, 3 processes each |
| SD 1.5, 512x512, 20 steps, ComfyUI `--force-fp16 --fp16-vae` + `cudnn.benchmark` | black picture, 2.42 s/step | correct picture (PSNR 45.5 dB / SSIM 0.998 against ComfyUI's default picture), **1.58 s/step** | ComfyUI's default (fp32 on these cards): **0.50 s/step** | one lane, 1 process per setting, 2 pictures each |
| openai-whisper `small`, `transcribe(fp16=True)`, 84 s of speech | `!!!!!!!!`: 0 of 255 words | all 255 words identical to fp32, 7.0 s | `fp16=False`: **2.8 s** | one lane, 1 process per setting, 2 runs each |
| openai-whisper `small`, weights stored in fp16 (`model.half()`, LayerNorm kept in fp32) | `!!!!!!!!` | identical transcript, 6.0 s, **641 MiB** peak allocated | 1110 MiB, 2.8 s | one lane, 1 process each |
| llama.cpp, Qwen3 8B Q4_K_M (does not use cuDNN) | 443 / 447 tok/s prompt, 47.0 / 46.8 generation | 443 / 443 prompt, 46.9 / 46.9 generation | | one lane, 2 processes |

Notes on the table:

- **Accuracy.** With the file, the error of fixed fp16 convolutions against fp32 is 2.9e-4 to 5.2e-4 of the signal (rms), which is normal fp16 rounding.
- **Whisper memory.** The whisper processes' reserved memory pool stayed at about 1510 MiB, because the model was loaded in fp32 and converted afterwards. Loading straight to fp16 was not tested.

Also seen, but **measured once** (first lane only, not yet repeated):

- **SDXL VAE at 1536x1536, full frame:** fits only in fp16 with the file (8.2 s, 3080 MiB). fp32 ran out of memory.
- **Flux `ae` VAE and Qwen-Image VAE at 1024x1024:**
  - without the file: all NaN;
  - with it: correct (PSNR 75 and 69 dB against fp32) at half the fp32 memory;
  - speed: 1.4 to 1.6x slower than fp32.
- **`torch.autocast`:** gives exactly the same NaN as `.half()`.
- **`channels_last`:** the file also fixes it, but channels_last is slower than NCHW here.

## With the cuBLAS half fixed too

The file fixes convolutions only. Linear layers and attention in fp16 go through cuBLAS, which on these cards also picks a slow tensor-core path, about 5 to 8x slower than fp32.

That half is already public, and the credit is theirs:

- **PyTorch issues #203966 and #206832:** calling cuBLAS with a *pedantic* compute type (`CUBLAS_COMPUTE_16F_PEDANTIC` / `CUBLAS_COMPUTE_32F_PEDANTIC`) avoids the slow path.
- **The `gtx16-fp16` package:** ships its own fp16 kernels for the same problem.

We used our own small ctypes implementation of the pedantic call. It is included as an experimental extra, [`extras/fp16fix.py`](extras/) (Linux, inference only). We did not test the `gtx16-fp16` package. With both halves fixed (errata file, `cudnn.benchmark`, and the pedantic call with fp16 accumulation):

| | ComfyUI's default on this card | fp16 with both fixes | evidence |
|---|---|---|---|
| SDXL 1024x1024, 20 steps, ComfyUI's loader / sampler / VAE | 87.9 s per warm picture (4.15 s/step); 96.1 s for the cold picture (4.56 s/step) | **61.9 s per warm picture (2.81 s/step): 1.42x faster**; 133.3 s for the cold picture (benchmark search) | one lane, 2 processes per setting, pictures bit-identical between processes |
| SD 1.5 512x512, 20 steps | 0.50 s/step, 11.2 s per warm picture, UNet peak 4000 MiB | 0.49 s/step (a tie), 10.4 s, **UNet peak 2271 MiB** | one lane, 1 process per setting |

Three costs come with these numbers:

- **The SDXL speed-up needs fp16 accumulation.** It changes the fine detail: PSNR 28.4 dB / SSIM 0.940 against the default picture. It is the same scene, but the fur and twigs differ. With fp32 accumulation the picture stays within 42.5 dB of the default, and the speed only ties it (4.40 s/step).
- **The cold picture of each process is slower.** The benchmark search costs 23.6 s on the first step and 56 s on the first fp16 VAE decode. The gain pays off from the second picture of a long-running process on.
- **The SDXL fp16 setting needed headroom.** It ran with `--reserve-vram 0.8`.

## How to use it

### ComfyUI

ComfyUI keeps these cards in fp32 by design. Its source says `#FP16 is just broken on these cards` and lists 1660, 1650, 1630, T500, T550, T600, MX550, MX450, CMP 30HX, T2000, T1000 and T1200. For SD 1.5, fp32 was also the fastest setting in our test.

With the variable set, fp16 options become safe to use:

- **`--fp16-vae`:** the VAE in fp16, at about half the VAE memory.
  - **Speed:** slower at 1024x1024 (1.6x for the SDXL VAE).
  - **Large sizes:** fp16 is what let a 1536x1536 full-frame decode fit in our test (measured once; fp32 ran out of memory). ComfyUI falls back to a tiled decode when the VAE runs out of memory, so this is about avoiding the tiled fallback, not about getting a picture at all.
  - **Not fixed:** the original SDXL 1.0 VAE can overflow in fp16 on any GPU. That is a separate, known problem the file does not fix.
- **`--force-fp16`:** the whole model in fp16. With the file it gives correct pictures, but on its own it is **slower** than ComfyUI's default (SD 1.5: 1.58 vs 0.50 s/step). Only worth it with the cuBLAS half fixed as well.
- **`--fast autotune`:** in ComfyUI's source (we read version 0.28.0; the version we tested was 0.33.0), this turns on cuDNN benchmark mode. It fixes the two slow 32x32 UNet layers.

Our tests imported ComfyUI 0.33.0's Python package and drove its loader, sampler and VAE directly, setting `cudnn.benchmark` in our own code. They did not go through the server UI or the `--fast autotune` flag.

Launchers: [`launchers/comfyui.sh`](launchers/comfyui.sh) and [`launchers/comfyui.bat`](launchers/comfyui.bat) (Windows portable build, not tested on Windows).

### AUTOMATIC1111 / Forge

**Not tested by us.** Add the variable to `webui-user.sh` or `webui-user.bat` ([`launchers/webui-user.sh`](launchers/webui-user.sh), [`launchers/webui-user.bat`](launchers/webui-user.bat)).

AUTOMATIC1111 already turns `cudnn.benchmark` on for GTX 16 cards (PR #4407, 2022). That is a partial workaround for this same bug: it changes which engine cuDNN picks, but does not block the bad one. In our first lane, benchmark mode alone still left NaN on some layers (a different layer in each of two runs; measured once).

With the file you can try running without full-precision switches such as `--no-half`; compare the pictures and the speed. Before that, run `repro_fp16_conv_nan.py` with the webui's own Python (`venv/bin/python` or `venv\Scripts\python.exe`). These tools often install a PyTorch with another cuDNN version, and then the file does nothing.

### diffusers (or any PyTorch program)

**Not tested by us.** Any PyTorch process reads the variable. Set it in the shell before starting Python; see [`launchers/diffusers_example.py`](launchers/diffusers_example.py).

Expect correct pictures and lower memory, not more speed: the fp16 linear layers and attention stay slow.

We always set the variable in the shell. Setting it in Python with `os.environ[...]` before `import torch` should work the same way, because PyTorch reads it when the first cuDNN convolution runs. We have not tested that.

### openai-whisper

Tested with the Python API and the `small` model. `transcribe()` uses fp16 on CUDA by default, and that default gives `!!!!!!!!` on these cards. With the variable set, the default works and the transcript is word-for-word identical to fp32.

`fp16=False` (`--fp16 False` on the command line) is still the fastest setting on this card (2.8 s against 7.0 s for 84 s of speech), and it needs no file. The file is for code that cannot switch fp16 off, and for storing the weights in fp16 to save memory.

Launchers: [`launchers/openai-whisper.sh`](launchers/openai-whisper.sh), [`launchers/openai-whisper.bat`](launchers/openai-whisper.bat). The `whisper` command line itself was not run by us.

For faster-whisper / CTranslate2 the file is not needed: we saw no NaN there. With the distil-large-v3 model on the same 84 s clip, `compute_type="int8_float32"` (asked for by name) was the fastest and smallest setting on this card: 1.8 s and 1136 MiB. "int8" and "float16" were slower (measured once).

## What this does NOT fix

- **Linear layers and attention in fp16 (cuBLAS).** Still slow. That needs the separate pedantic-compute-type fix (PyTorch #203966 / #206832) or the `gtx16-fp16` package (see Credits).
- **fp16 speed against fp32.** Fixed fp16 convolutions are still about 1.5x slower than fp32 on 3x3 layers through PyTorch. The two 32x32 UNet layers are about 9x slower unless `cudnn.benchmark` is on.
- **Other cuDNN versions.** The rules are ignored there. Engine numbers are specific to each cuDNN version.
- **Training.** Only forward (`ConvFwd`) and transposed / backward-data (`ConvBwdData`) engines are listed. Weight-gradient (`ConvBwdFilter`) engines were never examined, and training was not tested.
- **`TORCH_CUDNN_V8_API_DISABLED=1`.** That switches PyTorch to its old cuDNN path, where we saw the same NaN. We did not test the file together with that variable, so leave it unset.
- **NaN from real fp16 overflow.** One example is the original SDXL 1.0 VAE, which overflows on every GPU; there, use an fp16-safe VAE or fp32. In all our NaN cases the input to the failing layer was small and finite, and fp32 gave finite results.
- **Windows and other cards.** Not tested.

## Tested with

- **GPU:** GeForce GTX 1660 SUPER 6 GB (TU116), stock clocks, 130 W limit, PCIe Gen3 x4. The card was also driving a desktop (168 MiB). Other GPUs in the same machine were busy with unrelated work during the tests, and every test was pinned to this card.
- **Driver:** NVIDIA 610.43.02, open kernel module, built from source with a local change for another card in the same machine.
- **OS:** Ubuntu 24.04, Linux kernel 7.0.
- **Libraries:** PyTorch 2.13.0+cu126 (CUDA 12.6 runtime), cuDNN 9.10.2 (`91002`), cuBLAS 12.6.4.1.
- **Tools:** ComfyUI 0.33.0 (its Python package, used as a library), openai-whisper 20250625 (`small` model), llama.cpp commit 604cc43.
- **Cross-check, measured once:** PyTorch 2.6.0+cu124 with cuDNN 9.1.0 on the same card showed no NaN, but fp16 convolutions just as slow.

## Other cuDNN versions: making the list

We have only made the list for cuDNN 9.10.2. The method, for anyone who wants to make one for another version:

1. Run your fp16 workload, or `repro_fp16_conv_nan.py`, with cuDNN's API log on: `CUDNN_LOGLEVEL_DBG=3`, `CUDNN_LOGINFO_DBG=1` and `CUDNN_LOGDEST_DBG=cudnn.log`. The log is large; ours were 26 to 121 MB per run. It shows, for every `cudnnBackendExecute`, the engine id that ran and that engine's numerical notes.
2. Every executed engine whose notes include `CUDNN_NUMERICAL_NOTE_TENSOR_CORE` goes into the file. Use the right `operation` (`ConvFwd`, `ConvBwdData`) and your version as `cudnn_version_start` (end = start + 1).
3. Repeat with the new file until no tensor-core engine is executed.
4. Check with the repro script: 0 NaN, and fp16 time well below stock.

[`extras/`](extras/) shows which of our 18 rules mattered on our shapes. Lists for other cuDNN versions are welcome.

## Prior art and credits

**Status of this fix**, meaning the errata file used against this bug and the engine-level cause: **not found published so far.**

Two separate searches on 2026-12-01 (code and issue trackers; community forums, including Chinese and Japanese sites) did not find this fix, or the engine-level cause, published anywhere. If you know of earlier work, open an issue and we will credit it.

What was already known, and who to credit:

- **PyTorch issue #58123 (2021)** reported fp16 convolutions returning NaN on a GTX 1660, with a convolution-only repro. NVIDIA's cuDNN 8.2.1 and 8.2.2 release notes list "invalid values in convolution output" for GTX 16xx users as a known and then fixed issue. Our results fit a return of that bug on the current stack: that issue's repro fails again here, and the file fixes it. Which of PyTorch 2.13 or cuDNN 9.10.2 brought it back was not separated.
- **PyTorch issue #77955** (open) tracks NaN for GTX 16xx users.
- **Recent reports localising it to cuDNN's fp16 convolution:**
  - cornball-ai/whisper PR #43 (2026): GTX 1660 Ti, cuDNN 9.8;
  - sam-dumont/ace-step-1.5 PR #3 (2026): T1000;
  - cariboumnr-png/landcover-seg-unet issue #88 (2026): T600 / GTX 1650, cuDNN 91002, which names the missing tensor cores as a condition.

  All three work around it by bypassing cuDNN for the affected layer, or by turning fp16 off.
- **Leela Chess Zero (lc0) PR #849 (2019)** stops cuDNN's tensor-op math on GTX 16 cards because it is "very very slow (likely because the system emulates it)". That is the same idea, for speed.
- **AUTOMATIC1111 PR #4407 (2022) and #12924, and ComfyUI issue #884** steer cuDNN's choice with `cudnn.benchmark` on these cards.
- **The errata mechanism itself is not new:**
  - NVIDIA's cuDNN release notes recommend the frontend errata filter to block engines that give wrong results (other engines, other bugs);
  - TensorFlow/XLA ship errata rules and honour `CUDNN_ERRATA_JSON_FILE`;
  - PyTorch documents the variable.
- **The cuBLAS half (linear layers, attention)** is the work of PyTorch issues #203966 and #206832 (pedantic compute types) and the `gtx16-fp16` package (github.com/alexsorokoletov/gtx16-fp16). The package's README notes that cuBLAS treats every sm_75 device as having tensor cores.

## License

MIT, see [LICENSE](LICENSE). The errata file is plain data; copy it into your own projects freely.
