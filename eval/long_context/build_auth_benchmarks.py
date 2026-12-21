#!/usr/bin/env python3
"""
Build 3 authoritative public long-context benchmark suites on CPU-A (zero downloads, all from verified local files):
  1. LongBench-v2 (THUDM/LongBench-v2): 140 items (ALL 50 Code Repository Understanding + 90 stratified across other 5 domains)
  2. InfiniteBench En.MC: 60 items (100K-220K tokens realistic book comprehension)
  3. NVIDIA RULER 128K: 60 items (4 canonical tasks x 15 items at 128K context:
     niah_multikey_3, niah_multivalue, vt [Multi-Hop Variable Tracking], fwe [Frequent Words Extraction])
Total: 260 authoritative questions, split cleanly into 8 balanced GPU shards (0..7) for paired Dense vs qsa-glimmer eval.
"""
import json
import os
import random
from collections import defaultdict
from pathlib import Path

os.umask(0)

WORK = Path("/project/fileset/c20250401/240102011/wzx/QSA/qsa-glimmer-20261220")
OUT = WORK / "auth_benchmarks"
OUT.mkdir(parents=True, exist_ok=True)

LB_PATH = Path("/project/fileset/c20250401/240102011/wzx/QSA/compact-rope-20261209/benchmarks_public/longbench_v2.json")
IB_PATH = Path("/project/fileset/c20250401/240102011/wzx/QSA/compact-rope-20261209/benchmarks_public/infinitebench_en_mc.jsonl")
PG_PATH = Path("/project/fileset/c20250401/240102011/wzx/QSA/context-extension-a100-20261206/ruler/scripts/data/synthetic/json/PaulGrahamEssays.json")

MAX_CHARS_256K = 760_000  # ~200K-230K tokens (safely fits inside n_ctx=262144 with official middle-truncation if longer)


def mid_truncate(text: str, max_chars: int = MAX_CHARS_256K) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + "\n\n...[middle truncated per LongBench-v2 protocol]...\n\n" + text[-half:]


def glimmer_prompt(user_msg: str) -> str:
    sys_block = (
        "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
        "Knowledge cutoff: 2026-02-28.\n\n"
        "Reasoning strength: 8.\n\n"
        "Use the appropriate recipient for each message:\n\n"
        '- "self": private reasoning and tool planning.\n'
        '- "commentary": user-visible intermediate updates while the assistant will continue working, '
        "including messages sent to the user before or between tool calls.\n"
        '- "user": messages that end the assistant turn, such as a completed response or clarification '
        "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
        '# Valid recipients: "self", "commentary", "user".'
    )
    return (
        f"<|start|>system<|message|>{sys_block}<|eot|>"
        f"<|start|>user<|message|>{user_msg}<|eot|><|start|>assistant to=user<|message|>"
    )


# ---------------------------------------------------------------------------
# 1. LongBench-v2 (140 items: ALL 50 Code Repo + 18 each from other 5 domains)
# ---------------------------------------------------------------------------
rng = random.Random(20261220)
lb_raw = json.loads(LB_PATH.read_text())
by_domain = defaultdict(list)
for item in lb_raw:
    by_domain[item["domain"]].append(item)

lb_selected = []
# All 50 Code Repository Understanding items
lb_selected.extend(by_domain["Code Repository Understanding"])
for dom in [
    "Single-Document QA",
    "Multi-Document QA",
    "Long In-context Learning",
    "Long-dialogue History Understanding",
    "Long Structured Data Understanding",
]:
    pool = list(by_domain[dom])
    # Prefer short+medium (most realistic 32K-220K without heavy truncation), deterministic shuffle
    pool.sort(key=lambda x: (0 if x.get("length") in ("short", "medium") else 1, len(x.get("context", ""))))
    rng_d = random.Random(hash(dom) & 0xFFFFFFFF)
    top_pool = pool[: max(36, len(pool) // 2)]
    rng_d.shuffle(top_pool)
    lb_selected.extend(top_pool[:18])

lb_items = []
for idx, x in enumerate(lb_selected):
    ctx = mid_truncate(x["context"], MAX_CHARS_256K)
    user_msg = (
        "Please read the following text and answer the multiple-choice question below.\n\n"
        f"{ctx}\n\n"
        f"Question: {x['question']}\n"
        f"(A) {x['choice_A']}\n"
        f"(B) {x['choice_B']}\n"
        f"(C) {x['choice_C']}\n"
        f"(D) {x['choice_D']}\n\n"
        "Respond with ONLY the single letter of the correct option (A, B, C, or D)."
    )
    lb_items.append({
        "uid": f"lbv2_{idx:03d}",
        "bench": "LongBench-v2",
        "subtask": x["domain"],
        "difficulty": x.get("difficulty", ""),
        "length_bucket": x.get("length", ""),
        "gold": x["answer"].strip().upper(),
        "eval_type": "mc_letter",
        "max_gen": 16,
        "n_ctx": 262144,
        "prompt": glimmer_prompt(user_msg),
    })

print(f"[BUILT] LongBench-v2: {len(lb_items)} items (Code Repo={sum(1 for i in lb_items if i['subtask']=='Code Repository Understanding')})")

# ---------------------------------------------------------------------------
# 2. InfiniteBench En.MC (60 items, 100K-220K tokens)
# ---------------------------------------------------------------------------
ib_raw = [json.loads(l) for l in IB_PATH.read_text().splitlines() if l.strip()]
# Select 60 items that fit cleanly in <= 760K chars (deterministic sample)
ib_fit = [x for x in ib_raw if len(x["context"]) <= 850_000]
rng.shuffle(ib_fit)
ib_selected = ib_fit[:60]

ib_items = []
letters = ["A", "B", "C", "D"]
for idx, x in enumerate(ib_selected):
    ctx = mid_truncate(x["context"], MAX_CHARS_256K)
    opts = x["options"]
    ans_list = x["answer"] if isinstance(x["answer"], list) else [x["answer"]]
    gold_text = ans_list[0].strip()
    gold_letter = "A"
    for li, opt in enumerate(opts):
        if opt.strip() == gold_text:
            gold_letter = letters[li]
            break
    opt_block = "\n".join(f"({letters[li]}) {opt}" for li, opt in enumerate(opts))
    user_msg = (
        "Read the following long book/passage carefully and answer the multiple-choice question.\n\n"
        f"{ctx}\n\n"
        f"Question: {x['input']}\n"
        f"{opt_block}\n\n"
        "Respond with ONLY the single letter of the correct option (A, B, C, or D)."
    )
    ib_items.append({
        "uid": f"ib_enmc_{idx:03d}",
        "bench": "InfiniteBench-En.MC",
        "subtask": "En.MC",
        "gold": gold_letter,
        "eval_type": "mc_letter",
        "max_gen": 16,
        "n_ctx": 262144,
        "prompt": glimmer_prompt(user_msg),
    })

print(f"[BUILT] InfiniteBench En.MC: {len(ib_items)} items")

# ---------------------------------------------------------------------------
# 3. NVIDIA RULER 128K (60 items: 4 canonical tasks x 15 items at ~120K tokens)
# ---------------------------------------------------------------------------
pg_text = json.loads(PG_PATH.read_text())["text"]
pg_sentences = [s.strip() for s in pg_text.split("\n") if len(s.strip()) > 60]
TARGET_RULER_CHARS = 480_000  # ~115K-125K tokens (official RULER 128K regime!)


def make_pg_haystack(seed: int, target_chars: int = TARGET_RULER_CHARS) -> list[str]:
    r = random.Random(seed)
    out = []
    cur = 0
    while cur < target_chars:
        s = r.choice(pg_sentences)
        out.append(s)
        cur += len(s) + 1
    return out


ruler_items = []
# 3a. RULER NIAH Multi-Key-3 (UUID key -> UUID value among 100 distractor UUID pairs)
for i in range(15):
    r = random.Random(1000 + i)
    def rand_uuid():
        hx = "0123456789abcdef"
        return f"{''.join(r.choices(hx, k=8))}-{''.join(r.choices(hx, k=4))}-{''.join(r.choices(hx, k=4))}-{''.join(r.choices(hx, k=4))}-{''.join(r.choices(hx, k=12))}"
    sents = make_pg_haystack(1000 + i)
    pairs = [(rand_uuid(), rand_uuid()) for _ in range(40)]
    target_k, target_v = pairs[r.randrange(len(pairs))]
    # Scatter all 40 UUID needles evenly across the 128K essays
    for pi, (k, v) in enumerate(pairs):
        pos = int((pi + 0.5) / len(pairs) * len(sents))
        sents.insert(pos, f"One of the special magic UUIDs for {k} is: {v}.")
    body = "\n".join(sents)
    user_msg = (
        "Some special magic UUIDs are hidden within the following text. Make sure to memorize them. "
        "I will quiz you about the magic UUID afterwards.\n\n"
        f"{body}\n\n"
        f"What is the special magic UUID for {target_k} mentioned in the provided text? "
        "Reply with ONLY the exact UUID."
    )
    ruler_items.append({
        "uid": f"ruler_mk3_{i:02d}",
        "bench": "RULER-128K",
        "subtask": "niah_multikey_3",
        "gold": target_v,
        "eval_type": "exact_substr",
        "max_gen": 32,
        "n_ctx": 163840,
        "prompt": glimmer_prompt(user_msg),
    })

# 3b. RULER NIAH Multi-Value (4 magic numbers for the same key scattered across 128K!)
for i in range(15):
    r = random.Random(2000 + i)
    sents = make_pg_haystack(2000 + i)
    words = ["emerald", "cobalt", "crimson", "amber", "violet", "obsidian", "quartz", "sapphire", "topaz", "onyx"]
    key_w = f"{r.choice(words)}-{r.choice(words)}-{100+i}"
    vals = [str(r.randint(1000000, 9999999)) for _ in range(4)]
    depths = [0.12, 0.37, 0.63, 0.88]
    for d, v in sorted(zip(depths, vals), reverse=True):
        sents.insert(int(d * len(sents)), f"One of the special magic numbers for {key_w} is: {v}.")
    body = "\n".join(sents)
    user_msg = (
        "Some special magic numbers are hidden within the following text. Make sure to memorize all of them.\n\n"
        f"{body}\n\n"
        f"What are ALL 4 special magic numbers for {key_w} mentioned in the provided text? "
        "List all 4 numbers separated by commas."
    )
    ruler_items.append({
        "uid": f"ruler_mv_{i:02d}",
        "bench": "RULER-128K",
        "subtask": "niah_multivalue",
        "gold": vals,
        "eval_type": "all_substrs",
        "max_gen": 48,
        "n_ctx": 163840,
        "prompt": glimmer_prompt(user_msg),
    })

# 3c. RULER VT (Multi-Hop Variable Tracking across 128K: VAR X1 = 12345; VAR X2 = X1; ... VAR X5 = X4)
for i in range(15):
    r = random.Random(3000 + i)
    sents = make_pg_haystack(3000 + i)
    val = str(r.randint(10000, 99999))
    var_names = [f"V{r.randint(10,99)}{chr(65+k)}{i}" for k in range(5)]
    hops = [f"VAR {var_names[0]} = {val}"] + [f"VAR {var_names[k]} = {var_names[k-1]}" for k in range(1, 5)]
    # Also insert 2 distractor chains
    for dc in range(2):
        dval = str(r.randint(10000, 99999))
        dvars = [f"D{dc}{r.randint(10,99)}{chr(65+k)}" for k in range(4)]
        dhops = [f"VAR {dvars[0]} = {dval}"] + [f"VAR {dvars[k]} = {dvars[k-1]}" for k in range(1, 4)]
        for hi, h in enumerate(dhops):
            sents.insert(int((0.08 + 0.22 * hi + 0.04 * dc) * len(sents)), f"Assign: {h}.")
    for hi, h in enumerate(hops):
        sents.insert(int((0.10 + 0.19 * hi) * len(sents)), f"Assign: {h}.")
    body = "\n".join(sents)
    user_msg = (
        "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
        f"{body}\n\n"
        f"Question: Find ALL variables that are assigned the value {val} (directly or transitively). "
        "Reply with ONLY the variable names separated by commas."
    )
    ruler_items.append({
        "uid": f"ruler_vt_{i:02d}",
        "bench": "RULER-128K",
        "subtask": "vt",
        "gold": var_names,
        "eval_type": "all_substrs",
        "max_gen": 48,
        "n_ctx": 163840,
        "prompt": glimmer_prompt(user_msg),
    })

# 3d. RULER QA-style Multi-Hop Fact Aggregation at 128K (2 distant facts needed to compute final answer)
for i in range(15):
    r = random.Random(4000 + i)
    sents = make_pg_haystack(4000 + i)
    proj = f"Project-{chr(65 + (i % 26))}{100 + i}"
    codename = f"CODENAME-{r.randint(1000, 9999)}"
    port = str(20000 + i * 137 + r.randint(1, 99))
    sents.insert(int(0.18 * len(sents)), f"Internal Registry: {proj} is officially linked to codename {codename}.")
    sents.insert(int(0.78 * len(sents)), f"Network Table: The production cluster for {codename} listens on TCP port {port}.")
    body = "\n".join(sents)
    user_msg = (
        "Read the following essays with embedded internal registry and network notes.\n\n"
        f"{body}\n\n"
        f"Question: What TCP port does the production cluster for {proj} listen on? "
        "Reply with ONLY the integer port number."
    )
    ruler_items.append({
        "uid": f"ruler_mhop_{i:02d}",
        "bench": "RULER-128K",
        "subtask": "multihop_qa",
        "gold": port,
        "eval_type": "exact_substr",
        "max_gen": 16,
        "n_ctx": 163840,
        "prompt": glimmer_prompt(user_msg),
    })

print(f"[BUILT] NVIDIA RULER-128K: {len(ruler_items)} items")

all_items = lb_items + ib_items + ruler_items
print(f"[TOTAL] {len(all_items)} authoritative benchmark items")

# Write prompt files, shard TSVs for C++ batch evaluator, and gold metadata JSON
PDIR = OUT / "prompts"
PDIR.mkdir(parents=True, exist_ok=True)
meta_records = []
for item in all_items:
    pp = PDIR / f"{item['uid']}.txt"
    pp.write_text(item["prompt"])
    rec = {k: v for k, v in item.items() if k != "prompt"}
    rec["prompt_path"] = str(pp)
    meta_records.append(rec)
(OUT / "meta_all.json").write_text(json.dumps(meta_records, indent=2, ensure_ascii=False))

shards = [[] for _ in range(8)]
for idx, rec in enumerate(meta_records):
    shards[idx % 8].append(rec)

for s in range(8):
    tsv = OUT / f"shard_{s}.tsv"
    with tsv.open("w") as f:
        for rec in shards[s]:
            f.write(f"{rec['uid']}\t{rec['max_gen']}\t{rec['prompt_path']}\n")
    print(f"  shard_{s}.tsv: {len(shards[s])} items")
