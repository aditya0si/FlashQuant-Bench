"""Benchmark FP32, BF16, INT8, INT4, and ternary (2-bit) quantization on MicroGPT-Live."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys

import torch

from src.quant import apply_weight_only_quantization


@torch.no_grad()
def eval_val_loss(model, val_ids: torch.Tensor, batch_size: int = 32, seq_len: int = 256, iters: int = 30, device: str = "cuda", use_bf16: bool = False) -> float:
    torch.manual_seed(42)  # identical batches across every quantization tier
    model.eval()
    losses = []
    for _ in range(iters):
        ix = torch.randint(0, len(val_ids) - seq_len - 1, (batch_size,))
        x = torch.stack([val_ids[i : i + seq_len] for i in ix]).to(device)
        y = torch.stack([val_ids[i + 1 : i + seq_len + 1] for i in ix]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss = model(x, targets=y)["loss"]
        losses.append(float(loss.item()))
    return sum(losses) / len(losses)


def _fp32_storage_mb(model: torch.nn.Module) -> float:
    total = 0
    for m in model.modules():
        if isinstance(m, (torch.nn.Linear, torch.nn.Embedding)):
            total += m.weight.numel() * 4
    return total / (1024**2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--microgpt-dir", default="../MicroGPT-Live")
    p.add_argument("--checkpoint", default="outputs/microgpt_loop1.pt")
    p.add_argument("--out", default="outputs/quant_benchmark.json")
    args = p.parse_args()

    import importlib.util

    mg_dir = Path(args.microgpt_dir).resolve()

    def _load_mod(mod_name: str, file_path: Path):
        spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    mg_model_mod = _load_mod("mg_model", mg_dir / "src" / "model.py")
    mg_tok_mod = _load_mod("mg_tokenizer", mg_dir / "src" / "tokenizer.py")
    MicroGPT, ModelConfig = mg_model_mod.MicroGPT, mg_model_mod.ModelConfig
    ByteTokenizer = mg_tok_mod.ByteTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = mg_dir / args.checkpoint
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig(**blob["config"])
    base_model = MicroGPT(cfg).to(device)
    base_model.load_state_dict(blob["state_dict"])
    base_model.eval()

    text = (mg_dir / "data" / "tinyshakespeare.txt").read_text(encoding="utf-8")
    ids = torch.tensor(ByteTokenizer().encode(text), dtype=torch.long)
    val_ids = ids[int(0.9 * len(ids)) :]

    fp32_mb = _fp32_storage_mb(base_model)
    base_loss = eval_val_loss(base_model, val_ids, device=device, use_bf16=False)
    base_ppl = math.exp(min(base_loss, 20.0))

    rows = [
        {
            "format": "FP32",
            "packed_mb": round(fp32_mb, 3),
            "compression_vs_fp32": 1.0,
            "avg_weight_mse": 0.0,
            "val_loss": round(base_loss, 4),
            "val_ppl": round(base_ppl, 2),
            "ppl_retention_pct": 100.0,
        }
    ]

    if device == "cuda" and torch.cuda.is_bf16_supported():
        bf_loss = eval_val_loss(base_model, val_ids, device=device, use_bf16=True)
        bf_ppl = math.exp(min(bf_loss, 20.0))
        rows.append(
            {
                "format": "BF16",
                "packed_mb": round(fp32_mb / 2.0, 3),
                "compression_vs_fp32": 2.0,
                "avg_weight_mse": 0.0,
                "val_loss": round(bf_loss, 4),
                "val_ppl": round(bf_ppl, 2),
                "ppl_retention_pct": round(100.0 * base_ppl / bf_ppl, 1),
            }
        )

    for bits, label in [(8, "INT8 per-channel"), (4, "INT4 per-channel"), (2, "Ternary 2-bit")]:
        qm, stats = apply_weight_only_quantization(copy.deepcopy(base_model).cpu(), bits=bits)
        qm = qm.to(device)
        qloss = eval_val_loss(qm, val_ids, device=device, use_bf16=False)
        qppl = math.exp(min(qloss, 20.0))
        rows.append(
            {
                "format": label,
                "packed_mb": stats["packed_mb"],
                "compression_vs_fp32": stats["compression_vs_fp32"],
                "avg_weight_mse": stats["avg_weight_mse"],
                "val_loss": round(qloss, 4),
                "val_ppl": round(qppl, 2),
                "ppl_retention_pct": round(100.0 * base_ppl / qppl, 1),
            }
        )

    payload = {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "checkpoint": str(ckpt.name),
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
