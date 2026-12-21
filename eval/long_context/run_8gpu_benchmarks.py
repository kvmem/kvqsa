#!/usr/bin/env python3
"""
8x A100 Parallel Benchmark Suite for qsa-glimmer (Muse-Glimmer-1.5-30B Dense vs QSA).
Run with: python3 run_8gpu_benchmarks.py --shard <0..7>
Each shard runs independently on its assigned CUDA_VISIBLE_DEVICES GPU and writes
structured JSON results under $WORK/results/shard_<k>/.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.umask(0)

WORK = Path("/project/fileset/c20250401/240102011/wzx/QSA/qsa-glimmer-20261220")
BIN = WORK / "bin" / "glimmer_eval"
MODEL = WORK / "models" / "Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf"
MOD = WORK / "module_qsa_glimmer"
RES = WORK / "results"
ENG = WORK / "qsa-engine"


def glimmer_prompt(user_msg: str, reasoning_strength: int = 8, direct: bool = True) -> str:
    sys_block = (
        "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
        "Knowledge cutoff: 2026-02-28.\n\n"
        f"Reasoning strength: {reasoning_strength}.\n\n"
        "Use the appropriate recipient for each message:\n\n"
        '- "self": private reasoning and tool planning.\n'
        '- "commentary": user-visible intermediate updates while the assistant will continue working, '
        "including messages sent to the user before or between tool calls.\n"
        '- "user": messages that end the assistant turn, such as a completed response or clarification '
        "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
        '# Valid recipients: "self", "commentary", "user".'
    )
    suffix = "<|start|>assistant to=user<|message|>" if direct else "<|start|>assistant"
    return (
        f"<|start|>system<|message|>{sys_block}<|eot|>"
        f"<|start|>user<|message|>{user_msg}<|eot|>{suffix}"
    )


def run_eval(
    mode: str,
    kv_type: str,
    n_ctx: int,
    max_gen: int,
    out_json: Path,
    prompt_text: str | None = None,
    pad_to_tokens: int = 0,
    topk: int = 2048,
    extra_env: dict | None = None,
    n_batch: int = 512,
    n_ubatch: int = 512,
) -> dict:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(BIN),
        "--model", str(MODEL),
        "--mode", mode,
        "--kv-type", kv_type,
        "--n-ctx", str(n_ctx),
        "--n-batch", str(n_batch),
        "--n-ubatch", str(n_ubatch),
        "--max-gen", str(max_gen),
        "--out-json", str(out_json),
    ]
    if mode == "qsa":
        cmd += ["--module-dir", str(MOD), "--topk", str(topk), "--index-dtype", "f16"]
    if pad_to_tokens > 0:
        cmd += ["--pad-to-tokens", str(pad_to_tokens)]

    tmp_file = None
    if prompt_text is not None:
        tf = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, dir=str(out_json.parent))
        tf.write(prompt_text)
        tf.close()
        tmp_file = Path(tf.name)
        cmd += ["--prompt-file", str(tmp_file)]

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"/usr/local/cuda/compat:{ENG}/build-a100/bin:" + env.get("LD_LIBRARY_PATH", "")
    if extra_env:
        env.update(extra_env)

    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if tmp_file and tmp_file.exists():
        tmp_file.unlink()
    if p.returncode != 0:
        err = {
            "error": True,
            "returncode": p.returncode,
            "mode": mode,
            "kv_type": kv_type,
            "topk": topk,
            "n_ctx": n_ctx,
            "pad_to_tokens": pad_to_tokens,
            "wall_sec": round(time.time() - t0, 2),
            "stderr_tail": p.stderr[-1200:],
        }
        out_json.write_text(json.dumps(err, indent=2))
        print(f"[ERR] {out_json.name}: rc={p.returncode} {p.stderr[-200:]}", flush=True)
        return err

    data = json.loads(out_json.read_text())
    print(
        f"[OK] {out_json.name} | mode={mode} kv={kv_type} tok={data['prompt_tokens']} gen={data['gen_tokens']} "
        f"prefill={data['prefill_tps']:.1f} t/s decode={data['decode_tps']:.2f} t/s vram={data['vram_used_mb']:.0f} MB",
        flush=True,
    )
    return data


def load_haystack_chunks() -> list[str]:
    """Load real diverse source code & technical docs as haystack paragraphs (not repetitive garbage)."""
    sources = sorted((ENG / "src").glob("*.cpp")) + sorted((ENG / "src/models").glob("*.cpp")) + sorted((ENG / "ggml/src/ggml-cuda").glob("*.cu"))
    chunks = []
    for p in sources:
        try:
            txt = p.read_text(errors="ignore")
        except Exception:
            continue
        for i in range(0, len(txt), 2400):
            seg = txt[i : i + 2400].strip()
            if len(seg) > 400:
                chunks.append(f"// [Source: {p.name} chunk {i//2400}]\n{seg}\n")
    return chunks


# ---------------------------------------------------------------------------
# Shard 0: Q4_0 KV Full Speed & VRAM Ladder (8K -> 1M)
# ---------------------------------------------------------------------------
def shard_0():
    out_dir = RES / "shard_0_speed_q4"
    lengths = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
    rows = []
    for L in lengths:
        n_ctx = L + 512
        d = run_eval("dense", "q4_0", n_ctx, 64, out_dir / f"dense_{L}.json", pad_to_tokens=L)
        q = run_eval("qsa",   "q4_0", n_ctx, 64, out_dir / f"qsa_{L}.json",   pad_to_tokens=L, topk=2048)
        rows.append({"ctx": L, "dense": d, "qsa": q})
        (out_dir / "summary.json").write_text(json.dumps(rows, indent=2))


# ---------------------------------------------------------------------------
# Shard 1: FP16 KV Full Speed & VRAM Ladder (8K -> 512K)
# ---------------------------------------------------------------------------
def shard_1():
    out_dir = RES / "shard_1_speed_f16"
    lengths = [8192, 16384, 32768, 65536, 131072, 262144, 524288]
    rows = []
    for L in lengths:
        n_ctx = L + 512
        d = run_eval("dense", "f16", n_ctx, 64, out_dir / f"dense_{L}.json", pad_to_tokens=L)
        q = run_eval("qsa",   "f16", n_ctx, 64, out_dir / f"qsa_{L}.json",   pad_to_tokens=L, topk=2048)
        rows.append({"ctx": L, "dense": d, "qsa": q})
        (out_dir / "summary.json").write_text(json.dumps(rows, indent=2))


# ---------------------------------------------------------------------------
# Shard 2: Low-VRAM Host-KV Consumer GPU Ladder + Top-K Tradeoff Sweep
# ---------------------------------------------------------------------------
def shard_2():
    out_dir = RES / "shard_2_hostkv_and_topk"
    host_env = {"STUDY_KV_LOCATION": "host", "STUDY_HOST_MAP": "1"}
    host_rows = []
    for L in [32768, 65536, 131072, 262144, 524288]:
        n_ctx = L + 512
        d = run_eval("dense", "q4_0", n_ctx, 48, out_dir / f"hostkv_dense_{L}.json", pad_to_tokens=L, extra_env=host_env)
        q = run_eval("qsa",   "q4_0", n_ctx, 48, out_dir / f"hostkv_qsa_{L}.json",   pad_to_tokens=L, topk=2048, extra_env=host_env)
        host_rows.append({"ctx": L, "dense": d, "qsa": q})
        (out_dir / "hostkv_summary.json").write_text(json.dumps(host_rows, indent=2))

    topk_rows = []
    for L in [131072, 262144]:
        n_ctx = L + 512
        for tk in [1024, 2048, 4096, 8192]:
            q = run_eval("qsa", "q4_0", n_ctx, 64, out_dir / f"topk_{L}_{tk}.json", pad_to_tokens=L, topk=tk)
            topk_rows.append({"ctx": L, "topk": tk, "qsa": q})
            (out_dir / "topk_summary.json").write_text(json.dumps(topk_rows, indent=2))


# ---------------------------------------------------------------------------
# Strict Needle / Code-Config Retrieval QA Builder
# ---------------------------------------------------------------------------
NEEDLE_TEMPLATES = [
    ("DEPLOY_TOKEN_{i}", "SEC-{a}-{b}-GLIM", "In the production deployment manifest above, what is the exact value assigned to `DEPLOY_TOKEN_{i}`? Reply with ONLY the exact token string."),
    ("SHARD_PORT_{i}", "{p}", "In the cluster configuration notes embedded in the codebase above, what exact integer port number is configured for `SHARD_PORT_{i}`? Reply with ONLY the port number."),
    ("CHECKSUM_V{i}", "sha256:{h}", "In the verification audit block embedded in the codebase above, what is the exact `CHECKSUM_V{i}` string? Reply with ONLY the exact checksum string."),
]


def build_needle_prompt(chunks: list[str], target_chars: int, depth: float, idx: int) -> tuple[str, str]:
    key_t, val_t, q_t = NEEDLE_TEMPLATES[idx % len(NEEDLE_TEMPLATES)]
    key = key_t.format(i=idx + 101)
    val = val_t.format(
        a=f"{(idx * 37 + 19) % 90 + 10}",
        b=f"{(idx * 53 + 41) % 900 + 100}",
        p=f"{14000 + idx * 173}",
        h=f"{(idx * 7919 + 1234567):08x}{(idx * 3571 + 987654):08x}",
    )
    needle = f"\n/* === AUDIT CONFIG RECORD #{idx+101} ===\n * {key} = {val}\n * verified_by = release-bot-{idx+1}\n */\n"
    question = q_t.format(i=idx + 101)

    buf = []
    cur_len = 0
    ci = (idx * 17) % len(chunks)
    while cur_len < target_chars:
        s = chunks[ci % len(chunks)]
        buf.append(s)
        cur_len += len(s)
        ci += 1
    full = "".join(buf)[:target_chars]
    ins = int(len(full) * depth)
    body = full[:ins] + needle + full[ins:]
    user_msg = f"Below is a large codebase archive with embedded audit configuration records.\n\n{body}\n\nQuestion: {question}"
    return glimmer_prompt(user_msg, reasoning_strength=8, direct=True), val


def run_qa_suite(out_dir: Path, target_ctx: int, target_chars: int, depths: list[float], n_per_depth: int, topks: list[int]):
    chunks = load_haystack_chunks()
    results = []
    idx = 0
    for depth in depths:
        for rep in range(n_per_depth):
            prompt, gold = build_needle_prompt(chunks, target_chars, depth, idx)
            n_ctx = target_ctx + 4096
            row = {"id": idx, "target_ctx": target_ctx, "depth": depth, "gold": gold}
            d = run_eval("dense", "q4_0", n_ctx, 32, out_dir / f"ctx{target_ctx}_q{idx}_dense.json", prompt_text=prompt)
            row["dense_ok"] = gold in d.get("text", "")
            row["dense_text"] = d.get("text", "").strip()[:120]
            row["dense_tokens"] = d.get("prompt_tokens", 0)
            row["dense_decode_tps"] = d.get("decode_tps", 0)
            for tk in topks:
                q = run_eval("qsa", "q4_0", n_ctx, 32, out_dir / f"ctx{target_ctx}_q{idx}_qsa{tk}.json", prompt_text=prompt, topk=tk)
                row[f"qsa{tk}_ok"] = gold in q.get("text", "")
                row[f"qsa{tk}_text"] = q.get("text", "").strip()[:120]
                row[f"qsa{tk}_decode_tps"] = q.get("decode_tps", 0)
            results.append(row)
            idx += 1
            (out_dir / f"qa_{target_ctx}_summary.json").write_text(json.dumps(results, indent=2))
    return results


# ---------------------------------------------------------------------------
# Shard 3: 128K (15 Qs) + 256K (15 Qs) Strict QA (Dense vs QSA 2048 & 4096)
# ---------------------------------------------------------------------------
def shard_3():
    out_dir = RES / "shard_3_qa_128k_256k"
    # ~3.5 chars/token for code -> 128K ~ 430K chars, 256K ~ 860K chars
    run_qa_suite(out_dir, 131072, 420000, [0.10, 0.30, 0.50, 0.70, 0.90], 3, [2048, 4096])
    run_qa_suite(out_dir, 262144, 840000, [0.10, 0.30, 0.50, 0.70, 0.90], 3, [2048, 4096])


# ---------------------------------------------------------------------------
# Shard 4: 512K (15 Qs) + 1M (5 Qs) Ultra-Long Strict QA (NoPE Zero-Drift Proof!)
# ---------------------------------------------------------------------------
def shard_4():
    out_dir = RES / "shard_4_qa_512k_1m"
    run_qa_suite(out_dir, 524288,  1680000, [0.10, 0.30, 0.50, 0.70, 0.90], 3, [2048])
    run_qa_suite(out_dir, 1048576, 3300000, [0.10, 0.30, 0.50, 0.70, 0.90], 1, [2048])


# ---------------------------------------------------------------------------
# Shard 5: Long-Context Coding Agent Pack A — 48K Multi-File Bug Hunt & Audit
# ---------------------------------------------------------------------------
def shard_5():
    out_dir = RES / "shard_5_coding_audit"
    chunks = load_haystack_chunks()
    bg_code = "".join(chunks[:65])[:150000]  # ~45K tokens of real C++/CUDA repository code

    buggy_modules = [
        {
            "name": "bug_hunt_ring_buffer_and_auth",
            "files": [
                (0.18, "\n// FILE: services/ring_cache.py\n"
                       "class RingCache:\n"
                       "    def __init__(self, cap: int):\n"
                       "        self.cap = cap\n"
                       "        self.buf = [None] * cap\n"
                       "        self.head = 0\n"
                       "        self.size = 0\n"
                       "    def push(self, item):\n"
                       "        idx = (self.head + self.size) % self.cap\n"
                       "        self.buf[idx] = item\n"
                       "        if self.size < self.cap:\n"
                       "            self.size += 1\n"
                       "        else:\n"
                       "            self.head = (self.head + 2) % self.cap  # PLANTED BUG 1: skips 2 slots instead of 1!\n"
                       "    def items(self):\n"
                       "        return [self.buf[(self.head + i) % self.cap] for i in range(self.size)]\n"),
                (0.52, "\n// FILE: services/rate_limiter.py\n"
                       "class TokenBucket:\n"
                       "    def __init__(self, rate: float, capacity: float):\n"
                       "        self.rate = rate\n"
                       "        self.capacity = capacity\n"
                       "        self.tokens = capacity\n"
                       "        self.last_ts = 0.0\n"
                       "    def allow(self, now: float, cost: float = 1.0) -> bool:\n"
                       "        elapsed = now - self.last_ts\n"
                       "        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)\n"
                       "        self.last_ts = now\n"
                       "        if self.tokens > cost:  # PLANTED BUG 2: strict '>' rejects exact-balance requests (should be '>=')!\n"
                       "            self.tokens -= cost\n"
                       "            return True\n"
                       "        return False\n"),
                (0.84, "\n// FILE: services/hmac_verify.py\n"
                       "import hashlib, hmac\n"
                       "def verify_sig(secret: bytes, payload: bytes, sig_hex: str) -> bool:\n"
                       "    expected = hmac.new(secret, payload, hashlib.sha256).hexdigest()\n"
                       "    return expected == sig_hex.upper()  # PLANTED BUG 3: hexdigest() is lowercase & non-constant-time '=='!\n"),
            ],
            "expected_keywords": ["ring_cache.py", "rate_limiter.py", "hmac_verify.py", "compare_digest"],
        },
        {
            "name": "bug_hunt_kv_allocator_and_parser",
            "files": [
                (0.15, "\n// FILE: engine/kv_arena.py\n"
                       "class BlockArena:\n"
                       "    def __init__(self, total_blocks: int):\n"
                       "        self.free = list(range(total_blocks))\n"
                       "        self.in_use = set()\n"
                       "    def alloc(self, n: int):\n"
                       "        if len(self.free) < n:\n"
                       "            raise MemoryError('OOM')\n"
                       "        out = self.free[:n]\n"
                       "        self.free = self.free[n:]\n"
                       "        self.in_use.update(out)\n"
                       "        return out\n"
                       "    def release(self, ids):\n"
                       "        for b in ids:\n"
                       "            self.free.append(b)  # PLANTED BUG 1: double-free not checked & never removed from self.in_use!\n"),
                (0.49, "\n// FILE: engine/csv_parser.py\n"
                       "def parse_kv_line(line: str) -> dict:\n"
                       "    out = {}\n"
                       "    for pair in line.split(','):\n"
                       "        k, v = pair.split('=')  # PLANTED BUG 2: crashes if value contains '=' (needs split('=', 1)) & no strip()!\n"
                       "        out[k] = v\n"
                       "    return out\n"),
                (0.81, "\n// FILE: engine/checkpoint_merge.py\n"
                       "def weighted_merge(a: dict, b: dict, alpha: float) -> dict:\n"
                       "    res = {}\n"
                       "    for k in a:\n"
                       "        res[k] = a[k] * alpha + b.get(k, 0.0) * alpha  # PLANTED BUG 3: should be (1 - alpha) for b!\n"
                       "    return res\n"),
            ],
            "expected_keywords": ["kv_arena.py", "csv_parser.py", "checkpoint_merge.py", "1 - alpha"],
        },
    ]

    summary = []
    for task in buggy_modules:
        body = bg_code
        for pos_frac, code_snip in sorted(task["files"], key=lambda x: x[0], reverse=True):
            ins = int(len(body) * pos_frac)
            body = body[:ins] + code_snip + body[ins:]
        # Strip "# PLANTED BUG ..." comments so the model genuinely finds them!
        body_clean = re.sub(r"\s*#\s*PLANTED BUG.*", "", body)
        user_msg = (
            "You are a senior staff software engineer auditing the following ~45K-token repository snapshot.\n"
            "Three Python service/engine modules embedded inside this snapshot each contain a critical bug "
            "(logic bug, off-by-one, security/API bug, or memory/state bug).\n"
            "Find ALL 3 Python files, explain the exact root cause in each file, and provide the corrected Python code for each.\n\n"
            f"{body_clean}"
        )
        prompt = glimmer_prompt(user_msg, reasoning_strength=32, direct=True)
        row = {"task": task["name"]}
        for mode in ("dense", "qsa"):
            res = run_eval(mode, "q4_0", 65536, 2048, out_dir / f"{task['name']}_{mode}.json", prompt_text=prompt, topk=2048)
            txt = res.get("text", "")
            hits = sum(1 for kw in task["expected_keywords"] if kw.lower() in txt.lower())
            row[mode] = {
                "prompt_tokens": res.get("prompt_tokens"),
                "gen_tokens": res.get("gen_tokens"),
                "prefill_tps": res.get("prefill_tps"),
                "decode_tps": res.get("decode_tps"),
                "total_sec": res.get("total_sec"),
                "keyword_hits": hits,
                "keyword_total": len(task["expected_keywords"]),
            }
        summary.append(row)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


# ---------------------------------------------------------------------------
# Shard 6: Long-Context Executable Coding Agent Pack B (36K Context + Live Unit Tests!)
# ---------------------------------------------------------------------------
CODING_TASKS = [
    {
        "name": "ttl_lru_cache",
        "spec": (
            "Implement a Python class `TTLLRUCache` inside a single ```python ... ``` code block:\n"
            "- `__init__(self, capacity: int, default_ttl: float)`\n"
            "- `put(self, key: str, value, now: float, ttl: float | None = None) -> None`: inserts/updates key with expiry `now + (ttl if ttl is not None else default_ttl)`. "
            "Must evict expired entries first before evicting the least-recently-used live entry if at capacity. Must be O(1) amortized for get/put.\n"
            "- `get(self, key: str, now: float)`: returns value if present and `now < expiry` (and refreshes recency), else removes if expired and returns `None`.\n"
            "- `size(self, now: float) -> int`: returns count of non-expired keys at time `now`.\n"
            "Use ONLY Python standard library. Output ONLY the ```python ... ``` block."
        ),
        "tests": (
            "c = TTLLRUCache(2, 10.0)\n"
            "c.put('a', 1, 0.0)\n"
            "c.put('b', 2, 1.0)\n"
            "assert c.get('a', 2.0) == 1\n"
            "c.put('c', 3, 3.0)  # evicts 'b' (LRU)\n"
            "assert c.get('b', 3.5) is None\n"
            "assert c.get('a', 3.5) == 1\n"
            "assert c.get('c', 3.5) == 3\n"
            "assert c.get('a', 10.0) is None  # expired at t=10.0\n"
            "c.put('d', 4, 11.0, ttl=5.0)\n"
            "assert c.size(12.0) == 2  # 'c' (exp 13) and 'd' (exp 16)\n"
            "assert c.size(14.0) == 1  # only 'd'\n"
            "assert c.get('d', 15.9) == 4\n"
            "assert c.get('d', 16.0) is None\n"
        ),
    },
    {
        "name": "dag_scheduler",
        "spec": (
            "Implement a Python function `schedule_dag(tasks: dict[str, tuple[int, list[str]]]) -> dict` inside a single ```python ... ``` code block:\n"
            "- Input `tasks` maps `task_name -> (duration_int, list_of_dependency_names)`.\n"
            "- If a dependency name does not exist in `tasks`, raise `KeyError`.\n"
            "- If the graph contains a cycle, return `{'has_cycle': True, 'order': [], 'makespan': -1, 'earliest_start': {}}`.\n"
            "- Otherwise return:\n"
            "  - `'has_cycle': False`\n"
            "  - `'order'`: lexicographically smallest valid topological order (using min-heap Kahn's algorithm)\n"
            "  - `'earliest_start'`: dict mapping each task to its earliest possible start time (0 if no deps, else max(earliest_start[dep] + duration[dep]))\n"
            "  - `'makespan'`: total completion time `max(earliest_start[t] + duration[t])` (0 if empty).\n"
            "Use ONLY Python standard library. Output ONLY the ```python ... ``` block."
        ),
        "tests": (
            "r = schedule_dag({'c': (3, ['a', 'b']), 'b': (2, ['a']), 'a': (4, []), 'd': (1, ['c'])})\n"
            "assert r['has_cycle'] is False\n"
            "assert r['order'] == ['a', 'b', 'c', 'd']\n"
            "assert r['earliest_start'] == {'a': 0, 'b': 4, 'c': 6, 'd': 9}\n"
            "assert r['makespan'] == 10\n"
            "r2 = schedule_dag({'x': (1, ['y']), 'y': (1, ['x'])})\n"
            "assert r2['has_cycle'] is True and r2['makespan'] == -1\n"
            "r3 = schedule_dag({'b': (2, []), 'a': (5, []), 'c': (1, [])})\n"
            "assert r3['order'] == ['a', 'b', 'c'] and r3['makespan'] == 5\n"
        ),
    },
    {
        "name": "interval_coalescer",
        "spec": (
            "Implement a Python class `IntervalSet` inside a single ```python ... ``` code block representing a union of half-open integer intervals `[start, end)`:\n"
            "- `__init__(self)`\n"
            "- `add(self, start: int, end: int) -> None`: adds `[start, end)` (ignore if `start >= end`), merging overlapping or adjacent intervals (`[1,3)` and `[3,5)` merge to `[1,5)`).\n"
            "- `remove(self, start: int, end: int) -> None`: subtracts `[start, end)` from the set, splitting/trimming existing intervals as needed.\n"
            "- `contains(self, point: int) -> bool`: True iff `point` lies in some `[s, e)` (`s <= point < e`).\n"
            "- `total_length(self) -> int`: sum of `end - start` over all stored intervals.\n"
            "- `intervals(self) -> list[tuple[int, int]]`: sorted list of disjoint non-adjacent `(start, end)` tuples.\n"
            "Use ONLY Python standard library. Output ONLY the ```python ... ``` block."
        ),
        "tests": (
            "iv = IntervalSet()\n"
            "iv.add(1, 5); iv.add(5, 10); iv.add(15, 20)\n"
            "assert iv.intervals() == [(1, 10), (15, 20)]\n"
            "assert iv.total_length() == 14\n"
            "iv.remove(3, 7)\n"
            "assert iv.intervals() == [(1, 3), (7, 10), (15, 20)]\n"
            "assert iv.contains(2) and not iv.contains(3) and iv.contains(7)\n"
            "iv.add(2, 16)\n"
            "assert iv.intervals() == [(1, 20)] and iv.total_length() == 19\n"
            "iv.remove(0, 25)\n"
            "assert iv.intervals() == [] and iv.total_length() == 0\n"
        ),
    },
    {
        "name": "expr_evaluator",
        "spec": (
            "Implement a Python function `eval_expr(expr: str, env: dict[str, float] | None = None) -> float` inside a single ```python ... ``` code block:\n"
            "- Must implement a proper recursive-descent parser (DO NOT use Python `eval`, `exec`, or `ast.parse`).\n"
            "- Supports: float/int literals, variable identifiers (looked up in `env`, raise `NameError` if missing), `+`, `-`, `*`, `/`, unary `+`/`-`, right-associative `**`, parentheses `(...)`, and functions `min(a,b,...)`, `max(a,b,...)`, `abs(x)`.\n"
            "- Raise `ZeroDivisionError` on division by zero and `ValueError` on syntax errors.\n"
            "Use ONLY Python standard library. Output ONLY the ```python ... ``` block."
        ),
        "tests": (
            "assert abs(eval_expr('2 + 3 * 4') - 14.0) < 1e-9\n"
            "assert abs(eval_expr('2 ** 3 ** 2') - 512.0) < 1e-9\n"
            "assert abs(eval_expr('-x * (y + 3) / 2', {'x': 4, 'y': 5}) - (-16.0)) < 1e-9\n"
            "assert abs(eval_expr('max(1, min(10, abs(-7))) + 2.5') - 9.5) < 1e-9\n"
            "try:\n"
            "    eval_expr('1 / 0')\n"
            "    assert False\n"
            "except ZeroDivisionError:\n"
            "    pass\n"
        ),
    },
]


def extract_python_code(text: str) -> str:
    m = re.search(r"```python\s*(.*?)```", text, re.S)
    if m:
        return m.group(1)
    m = re.search(r"```\s*(.*?)```", text, re.S)
    return m.group(1) if m else text


def run_python_tests(code: str, tests: str) -> tuple[bool, str]:
    ns = {}
    try:
        exec(code, ns, ns)
        exec(tests, ns, ns)
        return True, "PASS"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def shard_6():
    out_dir = RES / "shard_6_coding_exec"
    chunks = load_haystack_chunks()
    # Embed 36K tokens of real codebase context before each coding task to test long-context coding stability!
    repo_context = "".join(chunks[20:75])[:120000]
    summary = []
    for task in CODING_TASKS:
        user_msg = (
            "You are working inside the following large C++/Python project repository (reference context):\n\n"
            f"{repo_context}\n\n"
            "Now complete the following standalone Python utility module for this repository:\n\n"
            f"{task['spec']}"
        )
        prompt = glimmer_prompt(user_msg, reasoning_strength=32, direct=True)
        row = {"task": task["name"]}
        for mode in ("dense", "qsa"):
            res = run_eval(mode, "q4_0", 49152, 2048, out_dir / f"{task['name']}_{mode}.json", prompt_text=prompt, topk=2048)
            code = extract_python_code(res.get("text", ""))
            (out_dir / f"{task['name']}_{mode}.py").write_text(code)
            passed, msg = run_python_tests(code, task["tests"])
            row[mode] = {
                "passed": passed,
                "test_msg": msg,
                "prompt_tokens": res.get("prompt_tokens"),
                "gen_tokens": res.get("gen_tokens"),
                "prefill_tps": res.get("prefill_tps"),
                "decode_tps": res.get("decode_tps"),
                "total_sec": res.get("total_sec"),
            }
            print(f"[TEST] {task['name']} ({mode}): {msg}", flush=True)
        summary.append(row)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


# ---------------------------------------------------------------------------
# Shard 7: Long-Context Visual HTML/SVG + Deep Research Synthesis (32K-50K Context)
# ---------------------------------------------------------------------------
def shard_7():
    out_dir = RES / "shard_7_visual_and_research"
    chunks = load_haystack_chunks()
    bg_30k = "".join(chunks[:48])[:100000]

    tasks = [
        (
            "pelican_svg_30k",
            bg_30k,
            "Ignore the reference repository dump above and create a single self-contained, crisp, visually charming HTML page containing a high-detail inline SVG of a **pelican riding a bicycle** (with proper wheels, spokes, frame, handlebars, pedals, pelican beak/pouch, wings, tail, sky/road background, and subtle CSS animation). Output ONLY the complete HTML starting with `<!DOCTYPE html>` and ending with `</html>`.",
            4096,
        ),
        (
            "hexagon_physics_30k",
            bg_30k,
            "Ignore the reference repository dump above and create a single self-contained interactive HTML5 Canvas web app showing **5 colorful glowing balls bouncing inside a smoothly rotating regular hexagon** with realistic 2D gravity, wall restitution, friction, motion trails, and live controls (rotation speed, gravity, reset). Output ONLY the complete HTML starting with `<!DOCTYPE html>` and ending with `</html>`.",
            4096,
        ),
        (
            "solar_system_30k",
            bg_30k,
            "Ignore the reference repository dump above and create a single self-contained interactive HTML5 Canvas **Solar System Orrery Simulator** featuring the Sun, all 8 planets with realistic relative orbital speeds, Saturn's rings, starfield background, zoom/pan, speed slider, play/pause, and clickable planet info panel. Output ONLY the complete HTML starting with `<!DOCTYPE html>` and ending with `</html>`.",
            6144,
        ),
    ]

    summary = []
    for name, bg, inst, max_gen in tasks:
        prompt = glimmer_prompt(f"Reference background archive:\n{bg}\n\nTask:\n{inst}", reasoning_strength=8, direct=True)
        row = {"task": name}
        for mode in ("dense", "qsa"):
            res = run_eval(mode, "q4_0", 49152, max_gen, out_dir / f"{name}_{mode}.json", prompt_text=prompt, topk=2048)
            txt = res.get("text", "")
            m = re.search(r"<!DOCTYPE html>.*?</html>", txt, re.S | re.I)
            html = m.group(0) if m else txt
            (out_dir / f"{name}_{mode}.html").write_text(html)
            row[mode] = {
                "prompt_tokens": res.get("prompt_tokens"),
                "gen_tokens": res.get("gen_tokens"),
                "prefill_tps": res.get("prefill_tps"),
                "decode_tps": res.get("decode_tps"),
                "total_sec": res.get("total_sec"),
                "html_bytes": len(html),
                "closed_html": "</html>" in html.lower(),
            }
        summary.append(row)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True, choices=range(8))
    args = ap.parse_args()
    dispatch = [shard_0, shard_1, shard_2, shard_3, shard_4, shard_5, shard_6, shard_7]
    print(f"=== STARTING SHARD {args.shard} on GPU {os.environ.get('CUDA_VISIBLE_DEVICES', '?')} ===", flush=True)
    t0 = time.time()
    dispatch[args.shard]()
    print(f"=== FINISHED SHARD {args.shard} in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
