# KVQSA — Lightweight Block-Sparse Query-Selective Attention Heads for Local Long-Context LLMs

**KVQSA** is a sub-project of **KVmem** providing a general, zero-backbone-training pipeline to retrofit **Qwen4-style Query-Selective Attention (QSA)** block-sparse routing heads onto any dense or hybrid local LLM (e.g., **Muse-Glimmer-1.5-30B**, **Qwen3.8-27B**).

- **HuggingFace Weights (`qsa-glimmer`)**: [huggingface.co/kvmem/qsa-glimmer](https://huggingface.co/kvmem/qsa-glimmer)
- **Technical Paper (arXiv-ready PDF)**: [paper/kvqsa_arxiv.pdf](paper/kvqsa_arxiv.pdf)

By freezing 100% of the base model weights and distilling lightweight per-layer block-routing heads (`<0.2%` parameter overhead, **~20 seconds** on 8× A100), KVQSA turns quadratic/linear long-context KV scans into **$O(1)$ constant-speed decoding** from **8K to 1,048,576 (1M) tokens** — delivering up to **`5.18×`–`8.97×` GPU-KV speedup** and **`48.89×` low-VRAM Host-KV speedup** with near-zero quality loss.

![KVQSA Generic Architecture](docs/figures/KVQSA_Generic_Architecture.svg)

---

## Headline Results

### 1. `qsa-glimmer` (`Muse-Glimmer-1.5-30B-UD-IQ4_XS`, 13 Global NoPE Layers)

| Metric / Benchmark | Dense Baseline | **`qsa-glimmer`** | Speedup / Delta |
| :--- | :---: | :---: | :---: |
| **QSA Head Overhead** | — | `+55.4M` params (`0.18%`, `+106 MiB` FP16) | 20.2s distill (8× A100) |
| **1M (`1,048,576`) Decode (`Q4_0 KV`)** | `9.21 tok/s` | **`47.71 tok/s`** (`24.43 GB` VRAM) | **`5.18×`** |
| **1M (`1,048,576`) Prefill (`Q4_0 KV`)** | `623.0 tok/s` | **`1,013.9 tok/s`** (saves 10.8 min) | **`1.63×`** |
| **512K Decode (`Q4_0 KV`)** | `15.56 tok/s` | **`48.72 tok/s`** (`20.48 GB` VRAM) | **`3.13×`** |
| **512K Low-VRAM `Host-KV` Decode** | `0.37 tok/s` | **`18.09 tok/s`** | **`48.89×`** |
| **260Q Public Long-Context Suite** (`~110K` avg) | `72.7%` (`189/260`) | **`72.3%` (`188/260`)** (`<2%` budget) | **`-0.4%`** (99.5% retention) |
| └─ `InfiniteBench En.MC` (60Q, 122K avg) | `88.3%` (`53/60`) | **`90.0%` (`54/60`)** | **`+1.7%`** |
| └─ `LongBench-v2 Code Repo` (50Q, 160K avg) | `46.0%` (`23/50`) | **`48.0%` (`24/50`)** | **`+2.0%`** |
| └─ `NVIDIA RULER-128K` (60Q, 108K avg) | `100.0%` (`60/60`) | **`98.3%` (`59/60`)** | `-1.7%` |
| **128K–1M Strict Needle QA** | `20/20` (`100%`) | **`20/20` (`100%`)** | `0.0%` |
| **36K Coding Agent / 45K 3-Bug Audit** | `4/4` · `8/8` | **`4/4` · `8/8`** | `100%` |
| **798Q Official Reasoning Suite (`xhigh`)** | `90.85%` (`725/798`) | **`90.23%` (`720/798`)** (`top_k=4096`) | **`-0.41pp` macro** (`99.3%` ret.) |
| └─ `LiveCodeBench` (100Q, sandbox exec) | `81.00%` (`81/100`) | **`83.00%` (`83/100`)** | **`+2.00pp` (`+2/-0`)** |
| └─ `MMLU` (500Q, 57 subjects) | `92.80%` (`464/500`) | **`92.60%` (`463/500`)** | **`-0.20pp` (`+0/-1`)** |
| └─ `GPQA Diamond` (198Q, full set) | `90.91%` (`180/198`) | `87.88%` (`174/198`) | `-3.03pp` (`+0/-6`) |

### 2. `Qwen3.8-27B` (16 Global Layers, RoPE-Compatible QSA)

- Validated end-to-end efficiency and long-context quality parity across `32K–1M` contexts and multi-step visual/coding Agent tasks (`+23%` to `+45%` decode speedup at 30K–128K with zero degradation). See [reports/qsa_qwen27b/TECHNICAL_REPORT.md](reports/qsa_qwen27b/TECHNICAL_REPORT.md).

---

## Repository Layout

```text
kvqsa/
├── docs/
│   ├── design_guide.md          # 5-step playbook to adapt QSA to any new LLM
│   ├── troubleshooting.md       # Battle-tested engineering gotchas & fixes
│   └── figures/                 # Vector SVG architecture & benchmark charts
├── pipeline/
│   ├── 1_capture/               # Calibration corpus builder & QK/attention capture
│   ├── 2_distill/               # Multi-GPU QSA head distillation (NoPE/RoPE, LeakyReLU annealing)
│   ├── 3_verify/                # 1028-tok full-block CUDA kernel equivalence verifier
│   └── 4_pack/                  # Zero-dependency GGUF sidecar injector for HuggingFace release
├── engine/
│   ├── patches/                 # Clean unified diffs against KVmem / llama.cpp
│   └── README.md                # Build flags & production environment variables
├── eval/
│   ├── long_context/            # 8K-1M speed ladder, Host-KV, LongBench-v2, InfiniteBench, RULER
│   ├── reasoning/               # GPQA Diamond (198), MMLU (500), LiveCodeBench (100) harness
│   └── visual_agent/            # 30K single-file HTML/SVG stress tests + Chrome verifier
├── models/
│   ├── muse-glimmer-1.5-30b/    # Model card, 13-layer mass512 table, HF release guide
│   └── qwen3.8-27b/             # Model card & summary metrics
└── reports/
    ├── qsa_glimmer/             # Full English technical report + verified HTML demos
    └── qsa_qwen27b/             # Full English technical report
```

---

## Quickstart (Production Deployment)

1. **Apply the engine patch** to your `KVmem` / `llama.cpp` checkout:
   ```bash
   git apply engine/patches/qsa_glimmer_engine.patch
   cmake -B build-a100 -DGGML_CUDA=ON -DLLAMA_BUILD_APP=OFF
   cmake --build build-a100 -j$(nproc)
   ```
2. **Pack distilled QSA weights into a standalone GGUF** (`+106 MiB` FP16):
   ```bash
   python3 pipeline/4_pack/pack_qsa_glimmer_gguf.py \
     --base-gguf Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf \
     --module-dir /path/to/module_qsa_glimmer \
     --out-gguf Muse-Glimmer-1.5-30B-UD-IQ4_XS-QSA.gguf
   ```
3. **Recommended production environment variables** (high-speed 1M prompt sparsity + 100% lossless self-consistency on 10K+ single-file code generation):
   ```bash
   export GLIMMER_QSA_ENABLE=1
   export GLIMMER_QSA_TOPK=2048
   export GLIMMER_QSA_PIN_RECENT=12288   # Pins the active generation window with zero overlap & zero extra VRAM
   ```
   For 8–16 GB consumer GPUs (Host-KV offload):
   ```bash
   export STUDY_KV_LOCATION=host
   export STUDY_HOST_MAP=1
   ```

---

## Documentation

- [5-Step New Model Onboarding Guide](docs/design_guide.md)
- [Engineering Troubleshooting & Gotchas](docs/troubleshooting.md)
- [`qsa-glimmer` Technical Report](reports/qsa_glimmer/TECHNICAL_REPORT.md)
- [`Qwen3.8-27B` QSA Technical Report](reports/qsa_qwen27b/TECHNICAL_REPORT.md)
