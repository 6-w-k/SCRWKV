"""Exact query-position Dy-WKV; see FIX_NOTES.md for interpretation and cost.

w[b,t,c] is the decay for output/query t, already divided by sequence length.
For i != t: score[t,i,c] = k[i,c] - (abs(t-i)-1)*w[t,c].
For i == t: score[t,t,c] = k[t,c] + u[c].
No quantization, spatial pooling, or silent static-decay fallback is used.
"""
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

_extension = None

def _cuda_extension():
    global _extension
    if _extension is None:
        source = Path(__file__).parent / 'cuda_new' / 'dynamic_wkv.cu'
        _extension = load(name='scrwkv_query_dynamic_v1', sources=[str(source)],
                          extra_cuda_cflags=['-O3'], verbose=True)
    return _extension

def reference(w, u, k, v):
    """Small-sequence independent dense oracle, with ordinary autograd."""
    t = k.shape[1]
    indices = torch.arange(t, device=k.device)
    distance = (indices[:, None] - indices[None, :]).abs().to(k.dtype) - 1
    scores = k[:, None, :, :] - distance[None, :, :, None] * w[:, :, None, :]
    diagonal = torch.eye(t, device=k.device, dtype=torch.bool)[None, :, :, None]
    scores = torch.where(diagonal, k[:, None, :, :] + u, scores)
    return (scores.softmax(dim=2) * v[:, None, :, :]).sum(dim=2)

class _DynamicWKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, u, k, v):
        y, logz = _cuda_extension().forward(w, u, k, v)
        ctx.save_for_backward(w, u, k, v, y, logz)
        return y

    @staticmethod
    def backward(ctx, grad):
        w, u, k, v, y, logz = ctx.saved_tensors
        gw, gu_tokens, gk, gv = _cuda_extension().backward(
            w, u, k, v, y, logz, grad.contiguous())
        return gw, gu_tokens.sum(dim=(0, 1)), gk, gv

def dynamic_wkv(w, u, k, v):
    if k.ndim != 3 or w.shape != k.shape or v.shape != k.shape or u.shape != (k.shape[2],):
        raise ValueError('Expected w,k,v [B,T,C], u [C]')
    if len({x.device for x in (w,u,k,v)}) != 1 or len({x.dtype for x in (w,u,k,v)}) != 1:
        raise ValueError('Inputs must share device and dtype')
    if k.dtype not in (torch.float32, torch.float64):
        raise TypeError('Verified implementation supports float32/float64 only')
    if k.numel() == 0:
        raise ValueError('Empty sequences are unsupported')
    if k.is_cuda:
        return _DynamicWKV.apply(*(x.contiguous() for x in (w,u,k,v)))
    if k.shape[1] > 256:
        raise ValueError('CPU reference limited to 256 tokens to prevent quadratic allocation')
    return reference(w,u,k,v)
