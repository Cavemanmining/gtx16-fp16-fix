# extras

`errata_min16_cudnn91002.json` is **not the file to use**. It is evidence of which rules matter.

We grew it from cuDNN's own API log: we blocked one engine, then added each tensor-core engine that cuDNN still ran, until it ran none. That took 16 of the 18 rules, using the 28 NCHW convolution shapes we tested:

- ConvFwd 9, 13, 14, 16, 17, 18, 19, 50, 58
- ConvBwdData 14, 30, 31, 39, 42, 45, 48

Results on those shapes (3 processes per file):

- **NaN:** none, the same as the full file.
- **Speed:** 0.998x the time of the full 18-rule file.
- **Picture:** an SD 1.5 picture bit-identical to the one made with the full file.

The two rules it drops, ConvFwd 24 and ConvBwdData 17, were found on channels_last and other shapes outside this set.

Use `../errata_gtx16xx_cudnn91002.json`. It is only two rules longer and covers more shapes.

For zero NaN alone, one rule is enough: ConvFwd engine 14. With only that rule, cuDNN falls back to other tensor-core engines. Those give correct results but run at the slow stock speed, 4.0x slower than with the full file.


## fp16fix.py (experimental: the cuBLAS half, Linux, inference only)

The errata file fixes convolutions. Linear layers and attention in fp16 still land on a slow cuBLAS tensor-core path on these
cards. `fp16fix.py` is the small ctypes helper we used for the SDXL speed result: it calls cuBLAS with a *pedantic* compute type
(the idea is from PyTorch issues #203966 / #206832). Use it in your own Python process, before the model runs:

```python
import fp16fix                      # with CUDNN_ERRATA_JSON_FILE already set in the environment
fp16fix.enable_for_gtx16("16F")     # does nothing (returns False) on any card that is not a no-tensor-core Turing
```

- `"16F"`: fp16 sums, fastest. SDXL 1024x1024 in our test: 61.9 s against 87.9 s per warm picture for ComfyUI's default
  (1.42x), but fine detail differs (PSNR 28.4 dB against the default picture).
- `"32F"`: fp32 sums, close to the default picture (42.5 dB), about default speed.

On our card (2026-12-01): an fp16 4096x2048x2048 linear layer 60.8 -> 7.0 ms; fp16 attention 2x10x4096x64 88.4 -> 28.3 ms;
0 NaN. It is not a ComfyUI node and was not tested through ComfyUI's server, on Windows, or for training.
