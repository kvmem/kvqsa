#!/usr/bin/env python3
"""
Build 6 rich, diverse, contiguous >=10K-token calibration documents (5 train + 1 held-out val)
tailored to Muse-Glimmer-1.5-30B's strengths (C++/CUDA systems code, Python code, long technical
prose/Markdown, structured JSON/logs, multi-doc needle/QA text, and mixed EN/ZH technical text).
"""
import os
from pathlib import Path

os.umask(0)
WORK = Path("/project/fileset/c20250401/240102011/wzx/QSA/qsa-glimmer-20261220")
ENG = WORK / "qsa-engine"
OLD = Path("/project/fileset/c20250401/240102011/wzx/QSA/context-extension-a100-20261206")
CAL = WORK / "calib_docs"
CAL.mkdir(parents=True, exist_ok=True)


def collect_text(files: list[Path], target_chars: int = 50000) -> str:
    parts = []
    total = 0
    for p in files:
        if not p.is_file():
            continue
        try:
            txt = p.read_text(errors="ignore")
        except Exception:
            continue
        if not txt.strip():
            continue
        header = f"\n// ===== FILE: {p.name} =====\n"
        parts.append(header + txt)
        total += len(header) + len(txt)
        if total >= target_chars:
            break
    return "\n".join(parts)[:target_chars]


# Doc 0: C++ / llama.cpp engine internals (systems programming)
cpp_files = sorted((ENG / "src").glob("*.cpp")) + sorted((ENG / "src/models").glob("*.cpp"))
(CAL / "doc0_cpp.txt").write_text(collect_text(cpp_files, 55000))

# Doc 1: CUDA kernels & headers (GPU / low-level systems code)
cu_files = sorted((ENG / "ggml/src/ggml-cuda").glob("*.cu")) + sorted((ENG / "ggml/src/ggml-cuda").glob("*.cuh"))
(CAL / "doc1_cuda.txt").write_text(collect_text(cu_files, 55000))

# Doc 2: Python ML/tooling scripts (Python coding)
py_files = sorted(ENG.rglob("*.py")) + sorted(OLD.rglob("*.py"))
(CAL / "doc2_python.txt").write_text(collect_text(py_files, 55000))

# Doc 3: Technical Markdown documentation & specs
md_files = sorted(ENG.rglob("*.md")) + sorted(OLD.rglob("*.md"))
(CAL / "doc3_markdown.txt").write_text(collect_text(md_files, 55000))

# Doc 4: Structured benchmark / multi-document prose & JSON logs
json_txt = []
for base in [OLD / "results", OLD / "prompts", OLD / "data", ENG / "include"]:
    if base.exists():
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix in (".json", ".txt", ".h", ".md") and p.stat().st_size < 200000:
                json_txt.append(p)
(CAL / "doc4_structured.txt").write_text(collect_text(json_txt, 55000))

# Doc 5 (HELD-OUT VALIDATION): Distinct C++ headers + different models + mixed technical content
val_files = sorted((ENG / "src/models").glob("q*.cpp")) + sorted((ENG / "src/models").glob("g*.cpp")) + sorted((ENG / "include").glob("*.h"))
(CAL / "doc5_val_heldout.txt").write_text(collect_text(val_files, 55000))

doc_list = [
    CAL / "doc0_cpp.txt",
    CAL / "doc1_cuda.txt",
    CAL / "doc2_python.txt",
    CAL / "doc3_markdown.txt",
    CAL / "doc4_structured.txt",
    CAL / "doc5_val_heldout.txt",
]
(CAL / "doc_list.txt").write_text("\n".join(str(p) for p in doc_list) + "\n")
for p in doc_list:
    print(f"[CALIB] {p.name}: {p.stat().st_size} bytes")
