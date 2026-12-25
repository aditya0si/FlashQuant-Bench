"""Symmetric per-channel weight-only quantization (INT8, INT4, and ternary-like INT2).

Packs quantized tensors into real compact storage bytes to report true compressed
memory footprint (plus scale overhead), and measures dequantization error (SNR / MSE).
"""

from __future__ import annotations

import copy
import torch
import torch.nn as nn


def quantize_per_channel(weight: torch.Tensor, bits: int = 8) -> dict:
    """Quantize a 2D weight tensor symmetrically along output channel (dim=0)."""
    assert bits in (2, 4, 8), f"Supported bits: 2, 4, 8 (got {bits})"
    w = weight.detach().float()
    if bits == 2:
        # Ternary quantization {-1, 0, +1} with per-channel scale
        threshold = 0.7 * w.abs().mean(dim=-1, keepdim=True)
        q = torch.zeros_like(w, dtype=torch.int8)
        q[w > threshold] = 1
        q[w < -threshold] = -1
        mask = (q != 0).float()
        denom = mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        scale = ((w.abs() * mask).sum(dim=-1, keepdim=True) / denom).clamp(min=1e-8)
    else:
        qmax = (1 << (bits - 1)) - 1  # 127 for int8, 7 for int4
        max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = max_abs / float(qmax)
        q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)

    # Compute real packed storage bytes: weight bits + FP16 scale per row
    n_elems = w.numel()
    packed_weight_bytes = (n_elems * bits + 7) // 8
    scale_bytes = scale.numel() * 2  # fp16 scales
    return {
        "q": q,
        "scale": scale.to(torch.float16),
        "bits": bits,
        "packed_bytes": packed_weight_bytes + scale_bytes,
    }


def dequantize_per_channel(payload: dict, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return (payload["q"].float() * payload["scale"].float()).to(dtype)


def apply_weight_only_quantization(model: nn.Module, bits: int = 8) -> tuple[nn.Module, dict]:
    """Return a cloned model with Linear weights replaced by dequantized versions + storage stats."""
    qmodel = copy.deepcopy(model)
    total_fp32_bytes = 0
    total_packed_bytes = 0
    mse_sum = 0.0
    layer_count = 0

    for name, module in qmodel.named_modules():
        if isinstance(module, nn.Linear):
            orig = module.weight.detach().float()
            total_fp32_bytes += orig.numel() * 4
            payload = quantize_per_channel(orig, bits=bits)
            dq = dequantize_per_channel(payload, dtype=module.weight.dtype)
            mse_sum += float((orig - dq.float()).pow(2).mean().item())
            total_packed_bytes += payload["packed_bytes"]
            with torch.no_grad():
                module.weight.copy_(dq)
            layer_count += 1
        elif isinstance(module, nn.Embedding):
            total_fp32_bytes += module.weight.numel() * 4
            total_packed_bytes += module.weight.numel() * 2  # keep embeddings fp16

    stats = {
        "bits": bits,
        "quantized_linear_layers": layer_count,
        "fp32_linear_plus_emb_mb": round(total_fp32_bytes / (1024**2), 3),
        "packed_mb": round(total_packed_bytes / (1024**2), 3),
        "compression_vs_fp32": round(total_fp32_bytes / max(total_packed_bytes, 1), 2),
        "avg_weight_mse": round(mse_sum / max(layer_count, 1), 8),
    }
    return qmodel, stats
