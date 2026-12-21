# `Qwen3.8-27B` QSA Technical Report: First-Generation Qwen4-Style QSA Efficiency Study

## Overview

This report summarizes our first-generation **Qwen4-style Query-Selective Attention (QSA)** head adaptation on **Qwen3.8-27B** (`D=256`, RoPE global attention layers), which served as the foundation for the generalized `KVQSA` pipeline.

## Core Design

- **Frozen Backbone**: 100% of Qwen3.8-27B base weights remain untouched; only lightweight per-global-layer block-routing projections (`index_q_proj`, `index_k_proj`, `RMSNorm`) are distilled via KL divergence against exact teacher block attention distributions (`r=4` block pooling).
- **Zero-Overlap Causal Masking**: Top-K selects strictly from historical blocks `0 .. own - 1`, while the active block `own` is always appended via `tail_ids`.
- **Efficiency-First Framing**: QSA is designed as a **zero-quality-loss speed and memory-bandwidth accelerator** for local long-context inference rather than an artificial context-extrapolation hack.

## Empirical Highlights

1. **Long-Context Strict QA (`30K–1M`)**: Matched Dense accuracy across native and extended windows (within `-1` to `+5` questions on 60–70Q suites) while cutting KV memory bandwidth proportionally to the sparsity ratio.
2. **Interactive Visual & Coding Agent Stress Tests (`30K`, Non-Thinking Greedy Parity)**:
   - Evaluated on interactive Solar System Orrery, Rotating Hexagon Physics, Pelican-on-Bicycle SVG, and Interactive HTML/PPT generation under strictly identical non-thinking greedy decoding settings.
   - Achieved **`1.23×` (`+22.9%`)** decode speedup at `30K` (`50.10` vs. `40.77 tok/s`), completing faster end-to-end with zero infinite-loop or repetition collapses.
3. **Lessons Carried Forward into `qsa-glimmer` (v2)**:
   - Hybrid SWA+NoPE models (`Muse-Glimmer-1.5-30B`) amplify QSA efficiency dramatically (`5.18×` at 1M GPU-KV, `48.89×` at 512K Host-KV) with 60% less index memory.
   - Adding `GLIMMER_QSA_PIN_RECENT` completely eliminates cross-function signature amnesia on 10K+ single-file code generation.
