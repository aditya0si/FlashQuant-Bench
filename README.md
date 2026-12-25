# FlashQuant-Bench

Pure-PyTorch **weight-only quantization benchmark** (`FP32`, `BF16`, **per-channel `INT8`**, **per-channel `INT4`**, and **ternary `2-bit`** `{-1, 0, +1}`) measuring true packed footprint, compression ratio, weight MSE, and **perplexity retention** on a real trained Transformer (`MicroGPT-Live`).

## Verified RTX 5060 Results (`MicroGPT-Live`, 4.3M params, TinyShakespeare val set)

| Format | Packed Size (MB) | Compression vs FP32 | Avg Weight MSE | Val Loss | Val PPL | PPL Retention |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FP32` (baseline) | `16.625` | `1.00x` | `0.0` | `1.5632` | `4.77` | `100.0%` |
| `BF16` | `8.312` | `2.00x` | `0.0` | `1.5632` | `4.77` | **`100.0%`** |
| **`INT8` per-channel** | **`4.246`** | **`3.92x`** | `3.0e-8` | `1.5633` | **`4.77`** | **`100.0%`** |
| **`INT4` per-channel** | **`2.199`** | **`7.56x`** | `9.0e-6` | `1.5849` | **`4.88`** | **`97.9%`** |
| **Ternary `2-bit` (`{-1,0,+1}`)** | **`1.175`** | **`14.15x`** | `1.09e-4` | `2.3603` | `10.59` | `45.1%` |

**Takeaway:** Symmetric per-channel **INT8** preserves **100.0%** perplexity at `3.92x` compression; **INT4** hits **`7.56x` compression (`2.2 MB`) at `97.9%` retention**; naive post-training **2-bit ternary** collapses to `45.1%` retention — empirically demonstrating why extreme ternary quantization requires quantization-aware training (QAT / BitNet).

## Run Locally
```bash
pytest tests/test_quant.py -v
python -m src.bench --microgpt-dir ../MicroGPT-Live
```
