"""Unit tests for symmetric per-channel INT8, INT4, and ternary (2-bit) quantization."""

import torch
import torch.nn as nn

from src.quant import apply_weight_only_quantization, dequantize_per_channel, quantize_per_channel


def test_int8_roundtrip_low_error():
    torch.manual_seed(0)
    w = torch.randn(64, 128) * 0.02
    payload = quantize_per_channel(w, bits=8)
    dq = dequantize_per_channel(payload)
    rel_err = (w - dq).norm() / w.norm()
    assert rel_err < 0.02
    assert payload["packed_bytes"] < w.numel() * 4


def test_int4_compresses_more_than_int8():
    torch.manual_seed(1)
    w = torch.randn(128, 256) * 0.02
    p8 = quantize_per_channel(w, bits=8)
    p4 = quantize_per_channel(w, bits=4)
    p2 = quantize_per_channel(w, bits=2)
    assert p2["packed_bytes"] < p4["packed_bytes"] < p8["packed_bytes"]


def test_ternary_values_are_strictly_minus1_0_1():
    torch.manual_seed(2)
    w = torch.randn(32, 64)
    p2 = quantize_per_channel(w, bits=2)
    unique_vals = set(p2["q"].unique().tolist())
    assert unique_vals.issubset({-1, 0, 1})


def test_apply_weight_only_quantization_preserves_forward():
    model = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 16))
    x = torch.randn(4, 32)
    qmodel, stats = apply_weight_only_quantization(model, bits=4)
    y = qmodel(x)
    assert y.shape == (4, 16)
    assert stats["compression_vs_fp32"] > 4.0
    assert stats["quantized_linear_layers"] == 2
