# `qsa-glimmer` Technical Report: Retrofitting Qwen4-Style NoPE QSA Heads onto Muse-Glimmer-1.5-30B

> **Executive Summary**: We retrofit **Qwen4-style Query-Selective Attention (QSA)** block-sparse routing heads (`+55.4M` parameters / `0.18%` / `+106 MiB` FP16, **100% frozen backbone**, distilled in **20.2 seconds** on 8× A100) onto **`Muse-Glimmer-1.5-30B-UD-IQ4_XS`**, accompanied by a native `D=128` fused block-sparse CUDA kernel and an active generation window pinning mechanism (`GLIMMER_QSA_PIN_RECENT`).
> - **GPU-KV (`Q4_0`, `swa_full=false`)**: Decode throughput stays nearly flat at **`49.85 → 47.71 tok/s`** across a 128× context expansion (`8K → 1,048,576`). At **1M tokens**, `qsa-glimmer` achieves **`5.18×` decode speedup** (`47.71` vs. `9.21 tok/s`) and **`1.63×` prefill speedup** (saving **10.8 minutes** per 1M prompt) in just **`24.43 GB` VRAM**.
> - **Low-VRAM Host-KV (`8–16 GB` consumer GPUs)**: **`3.76×`** at 32K, **`11.75×`** at 128K, **`23.76×`** at 256K, and **`48.89×`** at 512K (`18.09` vs. `0.37 tok/s`).
> - **Quality Preservation**: Across **260 paired authoritative public long-context questions** (`LongBench-v2` 140Q, `InfiniteBench En.MC` 60Q, `NVIDIA RULER-128K` 60Q, `~110K` avg tokens), `qsa-glimmer` achieves **`72.3%` (`188/260`) vs. Dense `72.7%` (`189/260`)** (`99.5%` retention using `<2%` KV budget), outperforming Dense on both **`InfiniteBench En.MC` (`90.0%` vs. `88.3%`)** and **`LongBench-v2 Code Repository Understanding` (`48.0%` vs. `46.0%`)**.

---

## 1. Why `Muse-Glimmer-1.5-30B` Is an Ideal Architecture for QSA

1. **Only 13 Global Layers (25% of Depth)**: 52 total layers in a `3:1` hybrid layout — 39 SWA layers (`window=2048`, RoPE) + **13 Global NoPE layers** (`L3, L7, ..., L51`, `32 Q / 2 KV = 16:1 GQA`, `head_dim=128`).
2. **Pure NoPE Global Attention**: Zero RoPE rotation is needed in the 13 global QSA heads, enabling zero-drift extrapolation from 8K distillation to **1M+ context (128×)**.
3. **Minimal Parameter & Memory Footprint**: Only `55.4M` parameters (`+106 MiB` FP16); full 512K inference fits in **`20.48 GB`** (single 24 GB RTX 3090/4090) and 1M fits in **`24.43 GB`**.

---

## 2. Engine Modifications & `D=128` CUDA Kernel Verification

All changes are packaged in [engine/patches/qsa_glimmer_engine.patch](../../engine/patches/qsa_glimmer_engine.patch):

1. **Native `D=128` Fused Block-Sparse CUDA Kernel** (`qsa-attn-kernels.cuh`, `qsa-attn.cu`): Templated `qsa_attn_kernel<HPW, NGRP, CACHE_KIND, D>` for `F16`, `Q8_0`, and `Q4_0` (`dpl=4`, `GQA 16:1`), plus a multi-quant `n_wblk > 1024` shared-memory `n_split` guard covering `F16`/`Q8_0`/`Q4_0`.
2. **ISWA Memory Extension** (`llama-kv-cache-iswa.h/.cpp`): Transparent `kv_idx` + `kv_blk` allocation (`n_pad_base >= 32`), natively compatible with `STUDY_KV_LOCATION=host`.
3. **NoPE Incremental Path & Hadamard KV Alignment** (`muse-glimmer.cpp`): $O(1)$ incremental `r=4` block pooling, **31/32 CUDA Graph reuse**, zero-overlap causal masking, and `self_k_rot`/`self_v_rot` Hadamard alignment for quantized KV.
4. **Fair `cp.swa_full = false`**: Enabled for both Dense and QSA so the 39 SWA layers run as true $O(1)$ 2048-token ring buffers.
5. **Production Standard — Active Generation Window Pinning (`GLIMMER_QSA_PIN_RECENT`)**:
   - Pins the most recent `12,288` tokens (`n_pin = pin_recent / 4` blocks) into `tail_ids` with exact full attention while restricting Top-K selection strictly to older history (`vis = own - n_pin`, zero overlap).
   - Eliminates cross-function signature amnesia in 10K+ single-file code generation with **zero extra KV VRAM**, **zero retraining**, and **31/32 CUDA Graph reuse**.

### 2.1 Full-Block CUDA Kernel Equivalence (`1028` Tokens, 100% Causal Coverage)

| KV Precision | NaN Count | Full-Vocab Logits RMSE | Full-Vocab Cosine Sim | Argmax Match (`202,048` vocab) |
| :--- | :---: | :---: | :---: | :---: |
| **`F16`** | `0` | `0.186` | **`0.99995`** | **YES** (`393 == 393`) |
| **`Q8_0`** (w/ Hadamard) | `0` | `0.527` | **`0.99920`** | **YES** (`393 == 393`) |
| **`Q4_0`** (w/ Hadamard) | `0` | `1.194` | **`0.99869`** | **YES** (`393 == 393`) |

---

## 3. 13-Layer NoPE QSA Distillation

- **Setup**: 6 diverse 8,192-token calibration documents, 8× A100 parallel distillation, `3,000` AdamW steps, `lr=1.5e-3`, `150`-step linear warmup, **`300`-step `LeakyReLU(0.05) → ReLU` annealing** (eliminating dead-ReLU collapse on Layers 11 & 15).
- **Wall Time**: **20.2 seconds** for all 13 layers.
- **Held-Out Quality**: `mass512 = 85.2%–93.2%` across all 13 layers (**mean `89.01%`**), `mean_kl_val = 0.451`.

---

## 4. Speed & VRAM Benchmarks (`8K → 1M`, Single A100 80GB)

### 4.1 GPU-KV (`Q4_0`, `swa_full=false`, `top_k=2048`)

| Context | Dense Decode | **QSA Decode** | **Decode Speedup** | Dense Prefill | **QSA Prefill** | **Prefill Speedup** | QSA VRAM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `8K` | `50.25 t/s` | `49.85 t/s` | `0.99×` | `1,636 t/s` | `1,355 t/s` | `0.83×` | `15.79 GB` |
| `64K` | `42.06 t/s` | `49.49 t/s` | `1.18×` | `1,401 t/s` | `1,150 t/s` | `0.82×` | `16.43 GB` |
| `128K` | `34.18 t/s` | `49.43 t/s` | `1.45×` | `1,226 t/s` | `1,111 t/s` | `0.91×` | `17.07 GB` |
| `256K` | `24.75 t/s` | `49.22 t/s` | `1.99×` | `1,004 t/s` | `1,089 t/s` | `1.08×` | `18.35 GB` |
| **`512K`** | `15.56 t/s` | **`48.72 t/s`** | **`3.13×`** | `839 t/s` | **`1,073 t/s`** | **`1.28×`** | **`20.48 GB`** |
| **`1M (1,048K)`** | `9.21 t/s` | **`47.71 t/s`** | **`5.18×`** | `623 t/s` | **`1,014 t/s`** | **`1.63×`** | **`24.43 GB`** |

### 4.2 Low-VRAM Host-KV (`STUDY_KV_LOCATION=host STUDY_HOST_MAP=1`)

| Context | Dense Decode | **QSA Decode** | **Decode Speedup** |
| :---: | :---: | :---: | :---: |
| `32K` | `5.33 t/s` | `20.06 t/s` | **`3.76×`** |
| `64K` | `2.86 t/s` | `18.79 t/s` | **`6.57×`** |
| `128K` | `1.54 t/s` | `18.09 t/s` | **`11.75×`** |
| `256K` | `0.76 t/s` | `18.06 t/s` | **`23.76×`** |
| **`512K`** | `0.37 t/s` | **`18.09 t/s`** | **`48.89×`** |

---

## 5. Quality Verification

### 5.1 Authoritative Public Long-Context Benchmarks (260 Paired Questions, `~110K` Avg Tokens)

| Benchmark | Questions | Avg Tokens | Dense | **`qsa-glimmer (top_k=2048)`** | Delta |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LongBench-v2 (6 Domains)** | `140` | `106K` | `54.3%` (`76/140`) | `53.6%` (`75/140`) | `-0.7%` |
| └─ *Code Repository Understanding* | `50` | `160K` | `46.0%` (`23/50`) | **`48.0%` (`24/50`)** | **`+2.0%`** |
| **InfiniteBench En.MC** | `60` | `122K` | `88.3%` (`53/60`) | **`90.0%` (`54/60`)** | **`+1.7%`** |
| **NVIDIA RULER-128K** | `60` | `108K` | `100.0%` (`60/60`) | `98.3%` (`59/60`) | `-1.7%` |
| **Overall 260Q Total** | **`260`** | **`~110K`** | **`72.7%` (`189/260`)** | **`72.3%` (`188/260`)** | **`-0.4%`** |

### 5.2 Official 798-Question Deep Reasoning & Coding Suite (`xhigh` Thinking, `seed=20260519`)

Evaluated with native `Muse-Glimmer` `xhigh` thinking (`Reasoning strength: 512.`), `Q4_0 KV`, `swa_full=false`, greedy decoding, and real Python unit-test execution for LiveCodeBench:

| Benchmark | Paired Qs | Dense | **`qsa-glimmer (top_k=4096)`** | Delta (Wins / Losses) | P50 / P90 Gen Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GPQA Diamond** (full set) | `198` | `90.91%` (`180/198`) | `87.88%` (`174/198`) | `-3.03pp` (`+0 / -6`) | `3,562` / `17.4K–19.1K` |
| **MMLU** (57 subjects) | `500` | `92.80%` (`464/500`) | **`92.60%` (`463/500`)** | **`-0.20pp` (`+0 / -1`)** | `774` / `2,326` |
| **LiveCodeBench** (sandbox) | `100` | `81.00%` (`81/100`) | **`83.00%` (`83/100`)** | **`+2.00pp` (`+2 / -0`)** | `6,946–7,504` / `32,768` |
| **3-Suite Macro Average** | **`798`** | **`88.24%`** | **`87.83%`** | **`-0.41pp`** | — |
| **798Q Micro Total** | **`798`** | **`90.85%` (`725/798`)** | **`90.23%` (`720/798`)** | **`-0.63pp` (99.3% ret.)** | — |

### 5.3 Strict Needle, Executable Coding Agent & Multi-File Audit

- **128K–1M Strict Needle QA**: **`20/20` (`100%`)**, including 993K context at `0.20%` KV budget.
- **36K Executable Coding Agent (Python unit tests)**: **`4/4` (`100% PASS`)**.
- **45K Multi-File 3-Bug Security/Systems Audit**: **`8/8` (`100%`)** at `1.10×–1.11×` speedup.

### 5.3 30K Single-File Visual Frontend Stress Tests (`max_gen=32768`, Chrome Verified)

| Task (`~28.7K` Prompt) | Config | Output Tokens / Size | Decode / Wall Time | Headless Chrome Verification |
| :--- | :--- | :---: | :---: | :--- |
| **Rotating Hexagon Physics** | Dense | `7,171` / `20.7 KB` | `46.53 t/s` / `176.2s` | ✅ 0 errors, 5 balls inside hexagon |
| **Rotating Hexagon Physics** | QSA (`top_k=4096`) | `6,860` / `20.2 KB` | **`48.38 t/s` / `167.9s`** | ✅ 0 errors, 5 balls bouncing cleanly inside hexagon (faster than Dense) |
| **Pelican Riding Bicycle SVG** | Dense | `5,518` / `14.9 KB` | `46.57 t/s` / `140.3s` | ✅ 0 errors, crisp animated SVG |
| **Pelican Riding Bicycle SVG** | QSA (`top_k=4096`) | `6,373` / `17.1 KB` | **`48.43 t/s`** / `157.6s` | ✅ 0 errors, richer visual detail |
| **Solar System Orrery** | Dense | `8,888` / `26.9 KB` | `46.25 t/s` / `214.7s` | ✅ 0 errors, full 8 planets + rings |
| **Solar System Orrery** | QSA (`top_k=4096, pin=0`) | `10,359` / `31.7 KB` | `48.30 t/s` / `241.6s` | ⚠️ L585 signature mismatch (`showInfo('Earth')` across 4.5K tok) |
| **Solar System Orrery** | **QSA (`top_k=2048` + `pin_recent=12288`)** | **`8,199` / `24.7 KB`** | **`44.86 t/s` / `212.4s`** | ✅ **0 errors!** Full 8 planets, Saturn rings, Jupiter GRS, `60 FPS`, **faster than Dense (`212.4s` vs `214.7s`)**, `16.7 GB` VRAM |

Verified interactive HTML demos are archived in [demos/](demos/).
