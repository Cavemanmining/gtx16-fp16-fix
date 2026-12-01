"""Half-precision helpers for NVIDIA GPUs without tensor cores (GTX 1650 / 1660 family, TU116 / TU117).

1. fp16 matrix multiply: PyTorch asks cuBLAS for a half GEMM with the default compute type; on these cards that lands on
   a tensor-core kernel that is only emulated and runs ~8x slower than fp32.  The same cuBLAS call with a *pedantic*
   compute type uses the plain kernel.  linear_half() makes that call directly (ctypes, PyTorch's own libcublas, no
   library is patched):
       compute="16F": CUBLAS_COMPUTE_16F_PEDANTIC, products accumulated in fp16 (fastest, larger rounding error)
       compute="32F": CUBLAS_COMPUTE_32F_PEDANTIC, products accumulated in fp32 (about fp32 speed, fp32-like accuracy)
   patch_linear() routes torch.nn.functional.linear through it for contiguous fp16 CUDA tensors (inference only).

2. fp16 convolutions: write_errata() writes a cuDNN "errata" file that blocks the tensor-core convolution engines; set
   CUDNN_ERRATA_JSON_FILE to its path BEFORE the first convolution.  The engine numbers are valid for one cuDNN version.
"""
import ctypes
import json
import os
import struct

import torch
import torch.nn.functional as F

_lib = None
_handle = None
_ONE_F, _ZERO_F = ctypes.c_float(1.0), ctypes.c_float(0.0)
_ONE_H = (ctypes.c_uint16 * 1)(struct.unpack("<H", struct.pack("<e", 1.0))[0])
_ZERO_H = (ctypes.c_uint16 * 1)(0)
_R16F = 2                                   # cudaDataType CUDA_R_16F
_COMPUTE = {"16F": 65, "32F": 69}           # CUBLAS_COMPUTE_16F_PEDANTIC, CUBLAS_COMPUTE_32F_PEDANTIC
_orig_linear = F.linear
stats = {"fast": 0, "plain": 0}

# cuDNN 9.10.2 engines that carry CUDNN_NUMERICAL_NOTE_TENSOR_CORE (listed from cuDNN's own API log on a GTX 1660 SUPER)
TENSOR_CORE_ENGINES = {"91002": {"ConvFwd": [9, 13, 14, 16, 17, 18, 19, 24, 50, 58],
                                 "ConvBwdData": [14, 17, 30, 31, 39, 42, 45, 48]}}


def _init():
    global _lib, _handle
    if _lib is None:
        (torch.zeros(2, 2, device="cuda") @ torch.zeros(2, 2, device="cuda"))  # PyTorch loads its cuBLAS
        path = os.path.join(os.path.dirname(os.path.dirname(torch.__file__)), "nvidia", "cublas", "lib", "libcublas.so.12")
        _lib = ctypes.CDLL(path if os.path.exists(path) else "libcublas.so.12")
        vp, i = ctypes.c_void_p, ctypes.c_int
        _lib.cublasGemmEx.argtypes = [vp, i, i, i, i, i, vp, vp, i, i, vp, i, i, vp, vp, i, i, i, i]
        _lib.cublasGemmEx.restype = i
        ll = ctypes.c_longlong
        _lib.cublasGemmStridedBatchedEx.argtypes = [vp, i, i, i, i, i, vp, vp, i, i, ll, vp, i, i, ll, vp, vp, i, i, ll, i, i, i]
        _lib.cublasGemmStridedBatchedEx.restype = i
        _handle = vp()
        if _lib.cublasCreate_v2(ctypes.byref(_handle)) != 0:
            raise RuntimeError("cublasCreate failed")


def linear_half(x, w, b=None, compute="32F"):
    """y = x @ w.T (+ b) for fp16 CUDA tensors: x [..., din], w [dout, din]."""
    _init()
    din, dout = w.shape[1], w.shape[0]
    xs = x.reshape(-1, din)
    if not xs.is_contiguous():
        xs = xs.contiguous()
    if not w.is_contiguous():
        w = w.contiguous()
    n = xs.shape[0]
    y = torch.empty(n, dout, dtype=torch.float16, device=x.device)
    if compute == "16F":
        al, be = ctypes.cast(_ONE_H, ctypes.c_void_p), ctypes.cast(_ZERO_H, ctypes.c_void_p)
    else:
        al, be = ctypes.cast(ctypes.byref(_ONE_F), ctypes.c_void_p), ctypes.cast(ctypes.byref(_ZERO_F), ctypes.c_void_p)
    # column-major view: A = w memory (din x dout), op(A) = A^T; B = x memory (din x n); C = y memory (dout x n)
    st = _lib.cublasGemmEx(_handle, 1, 0, dout, n, din, al, w.data_ptr(), _R16F, din, xs.data_ptr(), _R16F, din,
                           be, y.data_ptr(), _R16F, dout, _COMPUTE[compute], -1)
    if st != 0:
        raise RuntimeError(f"cublasGemmEx status {st}")
    if b is not None:
        y += b
    return y.reshape(*x.shape[:-1], dout)


def _scalars(compute, alpha=1.0):
    if compute == "16F":
        a = (ctypes.c_uint16 * 1)(struct.unpack("<H", struct.pack("<e", alpha))[0])
        return a, ctypes.cast(a, ctypes.c_void_p), ctypes.cast(_ZERO_H, ctypes.c_void_p)
    a = ctypes.c_float(alpha)
    return a, ctypes.cast(ctypes.byref(a), ctypes.c_void_p), ctypes.cast(ctypes.byref(_ZERO_F), ctypes.c_void_p)


def sdpa_half(q, k, v, compute="16F", chunk_mib=None):
    """scaled dot product attention for fp16 CUDA tensors [..., L, D] / [..., S, D] (no mask, no dropout):
    softmax(q @ k^T / sqrt(D)) @ v, both products through cuBLAS batched GEMM with a pedantic compute type.
    The [L, S] score matrix is built for a few heads at a time so that it stays near chunk_mib."""
    _init()
    if chunk_mib is None:
        chunk_mib = float(os.environ.get("FP16FIX_CHUNK_MIB", "256"))
    lead = q.shape[:-2]
    L, D = q.shape[-2], q.shape[-1]
    S, Dv = k.shape[-2], v.shape[-1]
    q3, k3, v3 = q.reshape(-1, L, D).contiguous(), k.reshape(-1, S, D).contiguous(), v.reshape(-1, S, Dv).contiguous()
    n = q3.shape[0]
    out = torch.empty(n, L, Dv, dtype=torch.float16, device=q.device)
    step = max(1, min(n, int(chunk_mib * 2 ** 20 // (L * S * 2))))
    keep1, al1, be = _scalars(compute, 1.0 / D ** 0.5)
    keep2, al2, _ = _scalars(compute, 1.0)
    for i in range(0, n, step):
        m = min(step, n - i)
        qc, kc, vc, oc = q3[i:i + m], k3[i:i + m], v3[i:i + m], out[i:i + m]
        scores = torch.empty(m, L, S, dtype=torch.float16, device=q.device)
        # row-major scores[L,S] is the column-major (S x L) matrix K Q^T = op(A) B with A = k memory (D x S), B = q memory (D x L)
        st = _lib.cublasGemmStridedBatchedEx(_handle, 1, 0, S, L, D, al1, kc.data_ptr(), _R16F, D, S * D, qc.data_ptr(), _R16F, D, L * D,
                                             be, scores.data_ptr(), _R16F, S, L * S, m, _COMPUTE[compute], -1)
        if st != 0:
            raise RuntimeError(f"cublasGemmStridedBatchedEx status {st}")
        attn = torch.softmax(scores, dim=-1)
        del scores
        # row-major out[L,Dv] is the column-major (Dv x L) matrix V^T attn^T = A B with A = v memory (Dv x S), B = attn memory (S x L)
        st = _lib.cublasGemmStridedBatchedEx(_handle, 0, 0, Dv, L, S, al2, vc.data_ptr(), _R16F, Dv, S * Dv, attn.data_ptr(), _R16F, S, L * S,
                                             be, oc.data_ptr(), _R16F, Dv, L * Dv, m, _COMPUTE[compute], -1)
        if st != 0:
            raise RuntimeError(f"cublasGemmStridedBatchedEx status {st}")
        del attn
    return out.reshape(*lead, L, Dv)


_orig_sdpa = F.scaled_dot_product_attention


def patch_attention(compute="16F"):
    """Route F.scaled_dot_product_attention through sdpa_half for unmasked fp16 CUDA calls (inference only)."""
    def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *args, **kw):
        if (query.dtype == torch.float16 and key.dtype == torch.float16 and value.dtype == torch.float16 and query.is_cuda
                and attn_mask is None and not is_causal and dropout_p == 0.0 and not args and not kw and not torch.is_grad_enabled()):
            stats["fast_attn"] = stats.get("fast_attn", 0) + 1
            return sdpa_half(query, key, value, compute)
        stats["plain_attn"] = stats.get("plain_attn", 0) + 1
        return _orig_sdpa(query, key, value, attn_mask, dropout_p, is_causal, *args, **kw)
    F.scaled_dot_product_attention = sdpa
    torch.nn.functional.scaled_dot_product_attention = sdpa


def unpatch_attention():
    F.scaled_dot_product_attention = _orig_sdpa
    torch.nn.functional.scaled_dot_product_attention = _orig_sdpa


def patch_linear(compute="32F"):
    """Route torch.nn.functional.linear through linear_half for fp16 CUDA inputs (no autograd support: inference only)."""
    def linear(input, weight, bias=None):
        if (input.dtype == torch.float16 and weight.dtype == torch.float16 and input.is_cuda and weight.dim() == 2
                and input.dim() >= 2 and not torch.is_grad_enabled() and input.numel() > 0):
            stats["fast"] += 1
            return linear_half(input, weight, bias, compute)
        stats["plain"] += 1
        return _orig_linear(input, weight, bias)
    F.linear = linear
    torch.nn.functional.linear = linear


def unpatch_linear():
    F.linear = _orig_linear
    torch.nn.functional.linear = _orig_linear


def write_errata(path, cudnn_version=None):
    """Write the cuDNN errata file that blocks the tensor-core convolution engines for this cuDNN version."""
    v = str(cudnn_version or torch.backends.cudnn.version())
    if v not in TENSOR_CORE_ENGINES:
        raise RuntimeError(f"engine list not measured for cuDNN {v}; list them from a cuDNN API log first")
    rules = [{"rule_id": f"no_tensor_cores_{op}_{e}", "operation": op, "engine": e,
              "cudnn_version_start": int(v), "cudnn_version_end": int(v) + 1}
             for op, engines in TENSOR_CORE_ENGINES[v].items() for e in engines]
    with open(path, "w") as f:
        json.dump({"version": 1, "rules": rules}, f, indent=1)
    return path


# ---------------------------------------------------------------------------------------------------------------------
# Guarded entry point for the package (added for publishing; the functions above are the exact code used in our tests).
_NO_TENSOR_CORE_NAMES = ("GTX 16", "MX450", "MX550", "T500", "T550", "T600", "T1000", "T1200", "T2000", "CMP 30HX")


def enable_for_gtx16(compute="16F", attention=True, benchmark=True, device=0):
    """Turn on the fp16 cuBLAS fix ONLY on a Turing card without tensor cores; returns True if it did anything.

    compute="16F": fp16 sums (fastest: SDXL 1.42x vs ComfyUI's default in our test, fine detail changes)
    compute="32F": fp32 sums (close to the default picture, about default speed)
    Inference only, Linux only (loads libcublas.so.12 from the PyTorch install). Call it once, before the model runs,
    in the same process, with CUDNN_ERRATA_JSON_FILE already set for the convolution half."""
    if not torch.cuda.is_available():
        return False
    p = torch.cuda.get_device_properties(device)
    if (p.major, p.minor) != (7, 5) or not any(n in p.name for n in _NO_TENSOR_CORE_NAMES):
        return False            # RTX / tensor-core cards: leave PyTorch untouched
    if os.name != "posix":
        return False
    torch.backends.cudnn.benchmark = bool(benchmark)
    patch_linear(compute)
    if attention:
        patch_attention(compute)
    return True
