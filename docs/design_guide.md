# 5-Step Guide: Adapting Qwen4-Style QSA Heads to Any New LLM

This guide describes the end-to-end engineering workflow to retrofit lightweight **Query-Selective Attention (QSA)** routing heads onto a new base model while keeping **100% of the base model weights frozen**.

---

## Step 1: Architecture Audit

Before writing any code, inspect the target GGUF / HuggingFace config to determine four structural parameters:

1. **Global vs. Local Layers**: Only attach QSA heads to **global full-attention layers** (skip SWA sliding-window layers, GDN/DeltaNet layers, or Mamba layers). Hybrid 3:1 architectures like `Muse-Glimmer-1.5-30B` (39 SWA + 13 Global) reduce QSA parameter and KV-index overhead by **75%**.
2. **Positional Encoding (NoPE vs. RoPE)**:
   - **NoPE global layers** (e.g., Muse-Glimmer): Do **not** apply RoPE to QSA keys/queries. `r=4` mean-pooled block keys extrapolate from 8K distillation to **1M+ context (128×)** with zero positional drift.
   - **RoPE global layers** (e.g., Qwen3.8-27B): Apply the base layer's RoPE to `k_raw` and `q_idx` before block pooling / scoring.
3. **Head Dimension (`D`) & GQA Ratio**: Verify whether `qsa-attn-kernels.cuh` already supports `(D, GQA, CACHE_KIND)` (`D=128` and `D=256`, `F16`/`Q8_0`/`Q4_0` are natively supported).
4. **KV Rotation (Hadamard)**: Check whether quantized KV (`Q4_0`/`Q8_0`) in `llama.cpp` enables `self_k_rot` / `self_v_rot`. If so, apply the exact same Hadamard rotation to `Qcur`/`Kcur`/`Vcur` before calling `GGML_OP_FLASH_ATTN_EXT` with `ids`.

---

## Step 2: Calibration Corpus & Target Attention Capture

Use `pipeline/1_capture/make_calib_docs.py` and `capture_glimmer_qk.cpp` to capture per-global-layer calibration tensors:

- **Corpus mix**: 6–8 diverse 8,192-token documents covering **long prose, technical documentation, multi-file source code, and long single-file HTML/JS/Python code** (including long-range function-definition-to-call dependencies).
- **Captured tensors per global layer**:
  - `X`: pre-attention RMSNorm hidden states `[d_model, T]`
  - `p_target`: exact teacher attention mass aggregated into `r=4` token blocks (`[T_q, n_blk]`, averaged across KV heads / GQA groups).
- **Runtime**: ~40 seconds on 1× A100 for a 30B model.

---

## Step 3: Multi-GPU Parallel Distillation (~20 Seconds)

Run `pipeline/2_distill/distill_glimmer_qsa.py` across all global layers in parallel (1 GPU per 1–2 layers on 8× A100):

- **QSA Head Architecture** (per global layer):
  - `index_q_proj`: `[d_model → n_idx_h × idx_dim]` (e.g., `4 × 128 = 512`) + `RMSNorm`
  - `index_k_proj`: `[d_model → idx_dim]` (`128`) → `r=4` mean-pool → `RMSNorm`
  - Block score: `S(q, b) = sum_{h=1..4} ReLU(q_idx[h] · k_blk[b])`
- **Loss**: KL divergence `KL(p_target || softmax(S / tau))` on causal history blocks.
- **Anti-Dead-ReLU Schedule (Critical)**:
  - `3,000` AdamW steps, `lr = 1.5e-3`, `150`-step linear warmup, cosine decay.
  - **`300`-step `LeakyReLU(0.05) → ReLU` annealing**: prevents early dead-ReLU collapse on sensitive middle layers.
- **Acceptance Gate**: Every global layer should achieve held-out **`mass512 >= 85%`** (fraction of teacher attention probability captured inside the top-512 blocks = 2,048 tokens out of 8,192).

---

## Step 4: Full-Block CUDA Kernel Equivalence Verification

Before running any benchmarks, run the **1028-token full-block equivalence test** (`pipeline/3_verify/glimmer_eval.cpp` with `top_k=1024`, covering 100% of causal tokens):

- Compare Dense FlashAttention vs. Sparse QSA Kernel across all three KV precisions (`F16`, `Q8_0`, `Q4_0`):
  - **`n_nan == 0`**
  - **Full-vocab logits cosine similarity `>= 0.9985`** (`F16 >= 0.9999`, `Q8_0 >= 0.999`, `Q4_0 >= 0.9985`)
  - **Argmax token match = `YES`**

If `Q8_0`/`Q4_0` cosine drops below `0.995` while `F16` is `0.9999`, you almost certainly missed Hadamard KV rotation (`self_k_rot`/`self_v_rot`).

---

## Step 5: Production Packing & `PIN_RECENT` Deployment

1. **Active Generation Window Pinning (`GLIMMER_QSA_PIN_RECENT`)**:
   - In long-context code generation (e.g., 30K–1M prompt + 8K–12K single-file output), pin the recent `12,288` tokens (`tail_ids`) with zero overlap against Top-K history (`vis = own - n_pin`).
   - Result: **zero extra KV VRAM**, **zero retraining**, **31/32 CUDA Graph reuse**, **100% elimination of cross-function signature amnesia**, while keeping `<1.5%` KV scan at 1M context.
2. **Standalone GGUF Packing**:
   - Run `pipeline/4_pack/pack_qsa_glimmer_gguf.py` to inject the FP16 QSA projections + FP32 norms (`+106 MiB` for 30B) directly into any quantized GGUF (`IQ4_XS`, `Q4_K_M`, `Q8_0`) for one-click HuggingFace distribution.
