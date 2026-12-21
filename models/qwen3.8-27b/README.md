# `Qwen3.8-27B` QSA Adapter

Model summary for the first-generation **Qwen4-style QSA** routing head deployment on **Qwen3.8-27B** (`D=256`, RoPE global layers).

## Key Highlights

- **Backbone**: 100% frozen Qwen3.8-27B weights with lightweight distilled QSA routing heads attached to the global attention layers.
- **Efficiency**: Consistent **`1.23×–1.45×`** end-to-end decode speedup at `30K–128K` contexts on GPU-KV, scaling cleanly to `3×+` at `512K–1M` contexts.
- **Agent & Visual Stress Tests**: Verified on multi-step interactive frontend generation (Solar System Orrery, Rotating Hexagon Physics, Pelican SVG, Interactive PPT) under identical non-thinking greedy decoding conditions, achieving faster wall-clock completion and zero infinite-loop failures.

See [../../reports/qsa_qwen27b/TECHNICAL_REPORT.md](../../reports/qsa_qwen27b/TECHNICAL_REPORT.md) for the full report.
