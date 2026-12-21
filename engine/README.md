# KVQSA Inference Engine Patches

This directory contains clean unified diffs against `KVmem` / `llama.cpp` enabling native QSA block-sparse inference.

## Included Patch

- `patches/qsa_glimmer_engine.patch` — Covers all 7 modified engine files:
  1. `ggml/src/ggml-cuda/qsa-attn-kernels.cuh` — Templated `D=128` fused block-sparse CUDA kernels (`F16`, `Q8_0`, `Q4_0`, `dpl=4`, `GQA 16:1`).
  2. `ggml/src/ggml-cuda/qsa-attn.cu` — `D=128` kernel dispatch and multi-quant (`F16`/`Q8_0`/`Q4_0`) `n_wblk > 1024` shared-memory `n_split` guard.
  3. `src/llama-kv-cache-iswa.h` & `src/llama-kv-cache-iswa.cpp` — Transparent `kv_idx` / `kv_blk` allocation for `LLM_ARCH_MUSE_GLIMMER` (`n_pad_base >= 32`, compatible with `STUDY_KV_LOCATION=host`).
  4. `src/models/muse-glimmer.cpp` — NoPE $O(1)$ incremental `r=4` block pooling, CUDA Graph reuse (31/32 hit rate), Hadamard KV rotation alignment (`self_k_rot`/`self_v_rot`), and **`GLIMMER_QSA_PIN_RECENT`** active generation window pinning.
  5. `src/llama-vocab.cpp` — `inkling2` pre-tokenizer registration (`GPT4O + ignore_merges=true`).
  6. `src/llama-context.cpp` — `graph_max_nodes >= 24576` for 512K–1M contexts.

## Build Instructions

```bash
git apply engine/patches/qsa_glimmer_engine.patch
cmake -B build-a100 -DGGML_CUDA=ON -DLLAMA_BUILD_APP=OFF
cmake --build build-a100 -j$(nproc)
```

## Runtime Environment Variables

| Variable | Default | Recommended (Prod) | Description |
| :--- | :---: | :---: | :--- |
| `GLIMMER_QSA_ENABLE` | `0` | `1` | Enable QSA block-sparse attention on the 13 global NoPE layers |
| `GLIMMER_QSA_TOPK` | `2048` | `2048` | Historical prompt Top-K token budget (in tokens, must be a multiple of 4) |
| `GLIMMER_QSA_PIN_RECENT` | `0` | `12288` | Number of most-recent tokens pinned with exact full attention (`tail_ids`, zero overlap with Top-K, zero extra KV VRAM) |
| `LLAMA_QSA_DENSE` | `0` | `0` | Force Dense FlashAttention fallback for A/B benchmarking |
| `STUDY_KV_LOCATION` | `gpu` | `host` (8–16GB GPU) | Offload KV cache to pinned host RAM for low-VRAM consumer GPUs (up to `48.89×` speedup at 512K) |
| `STUDY_HOST_MAP` | `0` | `1` (with `host`) | Enable zero-copy pinned host memory mapping |
