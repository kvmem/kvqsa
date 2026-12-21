#!/usr/bin/env python3
"""
Build the 798-question Muse-Glimmer-1.5 official reasoning benchmark suite:
  1. GPQA Diamond (198 questions, full set, max_gen=32768)
  2. MMLU (500 questions, stratified across all 57 subjects, seed=20260519, max_gen=16384)
  3. LiveCodeBench (100 questions from test6.jsonl, seed=20260519, max_gen=32768)
Uses exact native Muse-Glimmer xhigh thinking chat template (Reasoning strength: 512.).
Splits cleanly into 8 balanced GPU shards (shard_0.tsv .. shard_7.tsv).
"""
import json, os, random
from collections import defaultdict
from pathlib import Path
import pyarrow.parquet as pq

os.umask(0)
WORK = Path("/project/fileset/c20250401/240102011/wzx/QSA/qsa-glimmer-20261220")
BASE = WORK / "reasoning_benchmarks"
RAW = BASE / "raw"
PDIR = BASE / "prompts"
SDIR = BASE / "shards"
PDIR.mkdir(parents=True, exist_ok=True)
SDIR.mkdir(parents=True, exist_ok=True)

SEED = 20260519
LETTERS = ["A", "B", "C", "D"]


def glimmer_xhigh_prompt(user_msg: str) -> str:
    sys_block = (
        "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
        "Knowledge cutoff: 2026-02-28.\n\n"
        "Reasoning strength: 512.\n\n"
        "Use the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
        "including messages sent to the user before or between tool calls.\n"
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
        "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
        "# Valid recipients: \"self\", \"commentary\", \"user\"."
    )
    return (
        f"<|start|>system<|message|>{sys_block}<|eot|>"
        f"<|start|>user<|message|>{user_msg}<|eot|><|start|>assistant"
    )


items = []

# 1. GPQA Diamond (all 198)
t_gpqa = pq.read_table(RAW / "gpqa_diamond.parquet")
for i in range(t_gpqa.num_rows):
    q = str(t_gpqa["question"][i].as_py()).strip()
    ans = str(t_gpqa["answer"][i].as_py()).strip().upper()
    user_msg = (
        "Answer the following multiple-choice question. Think step by step carefully, "
        "and end your final response with a single line of the exact form `Answer: X` "
        "where X is one of A, B, C, or D.\n\n"
        f"{q}"
    )
    items.append({
        "uid": f"gpqa_{i:03d}",
        "bench": "gpqa_diamond",
        "answer": ans,
        "max_gen": 32768,
        "prompt": glimmer_xhigh_prompt(user_msg),
    })

# 2. MMLU (500 stratified across all 57 subjects)
t_mmlu = pq.read_table(RAW / "mmlu_all_test.parquet")
by_subj = defaultdict(list)
for i in range(t_mmlu.num_rows):
    subj = str(t_mmlu["subject"][i].as_py())
    by_subj[subj].append(i)

rng = random.Random(SEED)
selected_mmlu = []
subjs = sorted(by_subj.keys())
for s in subjs:
    rng.shuffle(by_subj[s])
# Round-robin pick 500 across all 57 subjects
pos = {s: 0 for s in subjs}
while len(selected_mmlu) < 500:
    added = False
    for s in subjs:
        if len(selected_mmlu) >= 500:
            break
        if pos[s] < len(by_subj[s]):
            selected_mmlu.append(by_subj[s][pos[s]])
            pos[s] += 1
            added = True
    if not added:
        break

for k, idx in enumerate(selected_mmlu):
    q = str(t_mmlu["question"][idx].as_py()).strip()
    subj = str(t_mmlu["subject"][idx].as_py())
    choices = t_mmlu["choices"][idx].as_py()
    ans_idx = int(t_mmlu["answer"][idx].as_py())
    ans = LETTERS[ans_idx]
    opts = "\n".join(f"{LETTERS[j]}. {choices[j]}" for j in range(min(4, len(choices))))
    user_msg = (
        f"Subject: {subj.replace('_', ' ')}\n\n"
        "Answer the following multiple-choice question. End your final response with "
        "`Answer: X` where X is one of A, B, C, or D.\n\n"
        f"{q}\n\n{opts}"
    )
    items.append({
        "uid": f"mmlu_{k:03d}",
        "bench": "mmlu",
        "subject": subj,
        "answer": ans,
        "max_gen": 16384,
        "prompt": glimmer_xhigh_prompt(user_msg),
    })

# 3. LiveCodeBench (100 questions from test6.jsonl)
lcb_rows = []
with open(RAW / "test6.jsonl") as f:
    for line in f:
        line = line.strip()
        if line:
            lcb_rows.append(json.loads(line))
lcb_rows.sort(key=lambda r: (r.get("contest_date", ""), r.get("question_id", "")))
rng_lcb = random.Random(SEED)
if len(lcb_rows) > 100:
    lcb_sel = rng_lcb.sample(lcb_rows, 100)
else:
    lcb_sel = lcb_rows

lcb_tests = {}
for k, r in enumerate(lcb_sel):
    uid = f"lcb_{k:03d}"
    starter = (r.get("starter_code") or "").strip()
    qcontent = (r.get("question_content") or "").strip()
    if starter:
        user_msg = (
            "You are an expert competitive programmer. Solve the following Python 3 problem.\n"
            "Complete the given starter code and output ONLY a single self-contained Python 3 "
            "solution inside a ```python ... ``` code block.\n\n"
            f"### Problem: {r.get('question_title', '')}\n\n{qcontent}\n\n"
            f"### Starter Code:\n```python\n{starter}\n```"
        )
    else:
        user_msg = (
            "You are an expert competitive programmer. Solve the following Python 3 problem.\n"
            "Read input from standard input (sys.stdin) and write output to standard output.\n"
            "Output ONLY a single self-contained Python 3 solution inside a ```python ... ``` code block.\n\n"
            f"### Problem: {r.get('question_title', '')}\n\n{qcontent}"
        )
    items.append({
        "uid": uid,
        "bench": "livecodebench",
        "question_id": r.get("question_id"),
        "platform": r.get("platform"),
        "difficulty": r.get("difficulty"),
        "starter_code": starter,
        "max_gen": 32768,
        "prompt": glimmer_xhigh_prompt(user_msg),
    })
    lcb_tests[uid] = {
        "question_id": r.get("question_id"),
        "starter_code": starter,
        "public_test_cases": r.get("public_test_cases"),
        "private_test_cases": r.get("private_test_cases"),
        "metadata": r.get("metadata"),
    }

# Save LCB tests separately (private_test_cases can be large)
(BASE / "lcb_tests.json").write_text(json.dumps(lcb_tests))

# Write prompts + balanced 8 shards (interleaved by benchmark!)
by_b = defaultdict(list)
for it in items:
    by_b[it["bench"]].append(it)

shards = [[] for _ in range(8)]
for bname in ["gpqa_diamond", "mmlu", "livecodebench"]:
    for idx, it in enumerate(by_b[bname]):
        shards[idx % 8].append(it)

meta = {}
for s_idx, sh in enumerate(shards):
    tsv_lines = []
    for it in sh:
        pfile = PDIR / f"{it['uid']}.txt"
        pfile.write_text(it["prompt"])
        tsv_lines.append(f"{it['uid']}\t{pfile}\t{it['max_gen']}")
        m = {k: v for k, v in it.items() if k != "prompt"}
        m["shard"] = s_idx
        meta[it["uid"]] = m
    (SDIR / f"shard_{s_idx}.tsv").write_text("\n".join(tsv_lines) + "\n")

(BASE / "meta.json").write_text(json.dumps(meta, indent=2))
print(f"Built {len(items)} items: gpqa={len(by_b['gpqa_diamond'])}, mmlu={len(by_b['mmlu'])}, lcb={len(by_b['livecodebench'])}")
for i, sh in enumerate(shards):
    print(f"  shard_{i}: {len(sh)} items")
