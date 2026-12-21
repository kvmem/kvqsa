# KVQSA Engineering Troubleshooting & Gotchas

A concise field guide to the 6 highest-impact bugs encountered during `qsa-glimmer` and `Qwen3.8-27B` development and their verified fixes.

---

### 1. `cp.swa_full = true` Silently Destroys Hybrid Model Speed & VRAM
- **Symptom**: On hybrid SWA + Global models (like Muse-Glimmer's 39 SWA + 13 Global layers), decode speed still degrades linearly with context length even when all 13 global layers use QSA, and KV VRAM is 4× higher than expected.
- **Root Cause**: `llama.cpp` defaults `cp.swa_full = true`, which allocates full-length `n_ctx` KV caches for all 39 SWA layers.
- **Fix**: Explicitly set `cp.swa_full = false` for **both** Dense and QSA evaluations. SWA layers immediately return to $O(1)$ 2048-token ring buffers, cutting KV VRAM by 75% and unlocking flat `49.85 → 47.71 tok/s` decode from 8K to 1M.

### 2. Quantized KV (`Q4_0`/`Q8_0`) Cosine Drop (`0.986` vs `0.9999` F16)
- **Symptom**: `F16` KV passes full-block kernel verification (`cos = 0.99995`), but `Q8_0` / `Q4_0` drops to `cos = 0.986` and produces degraded outputs.
- **Root Cause**: `llama.cpp` automatically enables Hadamard KV rotation (`inp_attn->self_k_rot` and `self_v_rot`) for quantized KV caches. Writing unrotated `Kcur`/`Vcur` or querying with unrotated `Qcur` into the sparse `qsa_attn_kernel` mismatches the dense path.
- **Fix**: Apply `llama_mul_mat_hadamard` to `Qcur`/`Kcur` (if `self_k_rot`) and `Vcur` (if `self_v_rot`) right before `cpy_k`/`cpy_v` and `GGML_OP_FLASH_ATTN_EXT`. Verified result: `Q8_0 cos = 0.99920`, `Q4_0 cos = 0.99869`, exact Argmax match.

### 3. Dead-ReLU Collapse on Middle Global Layers During Distillation
- **Symptom**: At `lr = 3e-3` with hard `ReLU` from step 0, certain middle layers (e.g., Layers 11 and 15 in Muse-Glimmer) stall at `mass512 = 49%–62%` while other layers reach `89%–93%`.
- **Fix**: Lower peak LR to `1.5e-3`, add `150`-step linear warmup, and anneal `LeakyReLU(0.05) → ReLU` linearly over the first `300` steps. Layers 11 & 15 immediately jump to `89.6%` and `88.6%` (`mean = 89.01%` across all 13 layers).

### 4. Function-Signature Amnesia on 10K+ Single-File Code Generation
- **Symptom**: Under a 28.7K background prompt, generating a 10.3K-token (31.7 KB) single-file HTML5 app causes a 1-line argument mismatch at the end of the file (e.g., passing `'Earth'` instead of a planet object to `showInfo(key)` defined 4,500 tokens earlier).
- **Root Cause**: Background prompt blocks compete directly with the model's own generated tokens for the fixed `top_k` slots.
- **Fix**: Enable **`GLIMMER_QSA_PIN_RECENT=12288`**. Pinning the recent 12K tokens into `tail_ids` while restricting Top-K to strictly older blocks (`vis = own - n_pin`) completely eliminates signature amnesia with **zero extra KV VRAM**, **zero retraining**, and **faster wall-clock time than Dense** (`212.4s` vs `214.7s`), even with `top_k=2048`.

### 5. `cudaErrorInvalidValue` Shared-Memory Overflow When `n_wblk > 1024` on `Q4_0`/`Q8_0`
- **Symptom**: Enabling `GLIMMER_QSA_PIN_RECENT=12288` (`n_wblk = 3648`) with `Q4_0 KV` crashes inside `ggml_backend_cuda_graph_compute` during 512-token prefill.
- **Root Cause**: `qsa-attn.cu` line 77 originally guarded `n_split` only for `k->type == GGML_TYPE_F16 && n_wblk > 1024`. For `Q4_0` at `n_tok=512`, `n_split=1` requested `3648 × 20 = 72,960 B` of dynamic shared memory, exceeding the 48 KB default CUDA limit.
- **Fix**: Remove the `F16`-only restriction (`if (n_wblk > 1024)`), applying the `n_split` guard uniformly to `F16`, `Q8_0`, and `Q4_0`.

### 6. `sched_reserve` `max_nodes` Assertion at 512K–1M Context
- **Symptom**: Context lengths `>= 512K` abort inside `sched_reserve` (`max_nodes = 5848` exceeded) due to chunked indexer scoring graphs.
- **Fix**: Set `graph_max_nodes >= 24576` in `src/llama-context.cpp` and cap indexer score chunk memory at `256 MiB` in `src/models/muse-glimmer.cpp`.
