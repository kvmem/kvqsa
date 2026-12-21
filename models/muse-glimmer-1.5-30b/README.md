# `qsa-glimmer` (`Muse-Glimmer-1.5-30B-UD-IQ4_XS-QSA`)

HuggingFace-ready Model Card & release summary for **Muse-Glimmer-1.5-30B** equipped with 13 distilled **Qwen4-style NoPE QSA** routing heads.

- **HuggingFace Repository**: [https://huggingface.co/kvmem/qsa-glimmer](https://huggingface.co/kvmem/qsa-glimmer)

## Architecture Summary

- **Base Model**: `Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf` (`14.59 GiB`, 100% frozen)
- **Backbone Layout**: 52 layers = 39 SWA layers (`window=2048`, RoPE) + **13 Global NoPE layers** (`L3, L7, ..., L51`, `32Q / 2KV = 16:1 GQA`, `D=128`)
- **QSA Head Overhead**: `+55.4M` parameters (`0.18%` of 30B) = **`+106 MiB`** packed FP16 (`Muse-Glimmer-1.5-30B-UD-IQ4_XS-QSA.gguf` ≈ `14.70 GiB`)
- **Distillation Cost**: **20.2 seconds** on 8× A100 (3,000 steps, `lr=1.5e-3`, 150-step warmup, 300-step `LeakyReLU(0.05)→ReLU` annealing)

## Per-Layer Held-Out Distillation Quality (`mass512`, 8K Docs)

All 13 global NoPE layers exceed `85%` teacher attention mass within top-512 blocks (`mean = 89.01%`, `mean_kl_val = 0.451`), with zero dead-ReLU collapse (`L11 = 89.6%`, `L15 = 88.6%`).

## Production Usage

```bash
export GLIMMER_QSA_ENABLE=1
export GLIMMER_QSA_TOPK=2048
export GLIMMER_QSA_PIN_RECENT=12288
```

## Packing Command

```bash
python3 ../../pipeline/4_pack/pack_qsa_glimmer_gguf.py \
  --base-gguf Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf \
  --module-dir /path/to/module_qsa_glimmer \
  --out-gguf Muse-Glimmer-1.5-30B-UD-IQ4_XS-QSA.gguf
```
