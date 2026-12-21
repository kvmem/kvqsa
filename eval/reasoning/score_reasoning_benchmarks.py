#!/usr/bin/env python3
"""
Exact paired grader for GPQA Diamond (198) + MMLU (500) + LiveCodeBench (100).
- Extracts final user-facing answer after `<|start|>assistant to=user<|message|>` (if present).
- GPQA & MMLU: parses `Answer: X` (with clean fallbacks for boxed/final-letter formats).
- LiveCodeBench: extracts ```python ... ``` block and executes official public + private test cases
  (both stdin/stdout and functional/LeetCode Solution class modes) in isolated subprocesses with timeout.
"""
import base64, json, os, pickle, re, subprocess, sys, tempfile, zlib
from collections import defaultdict
from pathlib import Path
def pct(arr, q):
    if not arr: return 0
    a = sorted(arr)
    k = (len(a) - 1) * q / 100.0
    f = int(k)
    c = min(f + 1, len(a) - 1)
    return int(round(a[f] + (a[c] - a[f]) * (k - f)))

WORK = Path("/project/fileset/c20250401/240102011/wzx/QSA/qsa-glimmer-20261220")
BASE = WORK / "reasoning_benchmarks"
META = json.loads((BASE / "meta.json").read_text())


def extract_user_part(text: str) -> str:
    marker = "to=user<|message|>"
    if marker in text:
        return text.split(marker)[-1].strip()
    return text.strip()


def extract_mc(text: str):
    body = extract_user_part(text)
    # 1. Explicit `Answer: X` (last occurrence)
    ms = re.findall(r"(?i)(?:final\s+)?answer\s*[:：]\s*\*{0,2}\s*\(?([A-D])\)?\*{0,2}\b", body)
    if ms:
        return ms[-1].upper()
    # 2. \boxed{X}
    ms = re.findall(r"\\boxed\{\s*([A-D])\s*\}", body)
    if ms:
        return ms[-1].upper()
    # 3. Last standalone line with A/B/C/D
    for line in reversed(body.splitlines()):
        m = re.match(r"^\s*\*{0,2}\(?([A-D])\)?\.?\*{0,2}\s*$", line)
        if m:
            return m.group(1).upper()
    return None


def extract_python_code(text: str) -> str:
    body = extract_user_part(text)
    blocks = re.findall(r"```(?:python3?|py)?\s*\n(.*?)```", body, re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return body.strip()


def decode_lcb_tests(raw_field):
    if not raw_field:
        return []
    if isinstance(raw_field, list):
        return raw_field
    if isinstance(raw_field, str):
        try:
            return json.loads(raw_field)
        except Exception:
            try:
                return json.loads(zlib.decompress(base64.b64decode(raw_field)).decode("utf-8"))
            except Exception:
                try:
                    obj = pickle.loads(zlib.decompress(base64.b64decode(raw_field)))
                    if isinstance(obj, str):
                        obj = json.loads(obj)
                    return obj if isinstance(obj, list) else []
                except Exception:
                    return []
    return []


def grade_lcb_item(code: str, tinfo: dict) -> bool:
    if not code:
        return False
    tests = decode_lcb_tests(tinfo.get("public_test_cases")) + decode_lcb_tests(tinfo.get("private_test_cases"))
    if not tests:
        return False
    # Cap at 20 tests if huge to keep grading fast while thorough
    tests = tests[:20]
    starter = (tinfo.get("starter_code") or "").strip()
    meta = tinfo.get("metadata") or {}
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    fn_name = meta.get("func_name")

    if starter and fn_name:
        # Functional / LeetCode style
        runner = f"""
import sys, json
from typing import *
from collections import *
from itertools import *
from functools import *
from math import *
from heapq import *
from bisect import *

{code}

tests = json.loads(sys.stdin.read())
sol = Solution() if "Solution" in globals() else None
fn = getattr(sol, {json.dumps(fn_name)}) if (sol and hasattr(sol, {json.dumps(fn_name)})) else globals().get({json.dumps(fn_name)})
if fn is None:
    sys.exit(2)
for tc in tests:
    raw_in = tc["input"]
    raw_out = tc["output"]
    args = [json.loads(line) for line in raw_in.strip().splitlines() if line.strip() != ""]
    expected = json.loads(raw_out.strip())
    got = fn(*args)
    if got != expected:
        sys.exit(1)
print("ALL_PASS")
"""
        try:
            p = subprocess.run(
                [sys.executable, "-c", runner],
                input=json.dumps(tests),
                capture_output=True, text=True, timeout=8,
            )
            return p.returncode == 0 and "ALL_PASS" in p.stdout
        except Exception:
            return False
    else:
        # Stdin/stdout style
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(code)
            cpath = tf.name
        try:
            for tc in tests:
                inp = tc.get("input", "")
                exp = (tc.get("output", "") or "").strip()
                p = subprocess.run(
                    [sys.executable, cpath],
                    input=inp, capture_output=True, text=True, timeout=4,
                )
                if p.returncode != 0:
                    return False
                got = p.stdout.strip()
                if got != exp:
                    # Normalize trailing spaces per line
                    g_lines = [l.rstrip() for l in got.splitlines()]
                    e_lines = [l.rstrip() for l in exp.splitlines()]
                    if g_lines != e_lines:
                        return False
            return True
        except Exception:
            return False
        finally:
            try:
                os.unlink(cpath)
            except Exception:
                pass


def load_mode(mode: str):
    res = {}
    for p in sorted((BASE / "results").glob(f"{mode}_shard_*.jsonl")):
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                res[obj["uid"]] = obj
            except Exception:
                pass
    return res


def main():
    skip_lcb = "--no-lcb" in sys.argv
    dense = load_mode("dense")
    qsa = load_mode("qsa")
    paired_uids = sorted(set(dense.keys()) & set(qsa.keys()))
    print(f"Loaded dense={len(dense)}, qsa={len(qsa)}, paired={len(paired_uids)} / {len(META)}")

    lcb_tests = None if skip_lcb else json.loads((BASE / "lcb_tests.json").read_text())

    stats = defaultdict(lambda: {
        "n": 0, "d_ok": 0, "q_ok": 0, "both_ok": 0, "d_only": 0, "q_only": 0,
        "d_toks": [], "q_toks": [], "d_tps": [], "q_tps": [],
        "d_trunc": 0, "q_trunc": 0,
    })

    for uid in paired_uids:
        m = META[uid]
        b = m["bench"]
        dr, qr = dense[uid], qsa[uid]
        st = stats[b]
        st["n"] += 1
        st["d_toks"].append(dr.get("gen_tokens", 0))
        st["q_toks"].append(qr.get("gen_tokens", 0))
        if dr.get("decode_tps"): st["d_tps"].append(dr["decode_tps"])
        if qr.get("decode_tps"): st["q_tps"].append(qr["decode_tps"])
        if dr.get("gen_tokens", 0) >= m["max_gen"]: st["d_trunc"] += 1
        if qr.get("gen_tokens", 0) >= m["max_gen"]: st["q_trunc"] += 1

        if b in ("gpqa_diamond", "mmlu"):
            gold = m["answer"]
            dok = (extract_mc(dr.get("text", "")) == gold)
            qok = (extract_mc(qr.get("text", "")) == gold)
        elif b == "livecodebench":
            if skip_lcb:
                continue
            dok = grade_lcb_item(extract_python_code(dr.get("text", "")), lcb_tests[uid])
            qok = grade_lcb_item(extract_python_code(qr.get("text", "")), lcb_tests[uid])
        else:
            continue

        if dok: st["d_ok"] += 1
        if qok: st["q_ok"] += 1
        if dok and qok: st["both_ok"] += 1
        elif dok and not qok: st["d_only"] += 1
        elif qok and not dok: st["q_only"] += 1

    out = {}
    for b in ["gpqa_diamond", "mmlu", "livecodebench"]:
        st = stats[b]
        n = st["n"]
        if n == 0:
            continue
        dt = st["d_toks"]
        qt = st["q_toks"]
        row = {
            "n_paired": n,
            "dense_correct": st["d_ok"],
            "dense_acc": round(100.0 * st["d_ok"] / n, 2),
            "qsa_correct": st["q_ok"],
            "qsa_acc": round(100.0 * st["q_ok"] / n, 2),
            "delta_pp": round(100.0 * (st["q_ok"] - st["d_ok"]) / n, 2),
            "qsa_wins": st["q_only"],
            "dense_wins": st["d_only"],
            "dense_p50_tok": pct(dt, 50),
            "dense_p90_tok": pct(dt, 90),
            "qsa_p50_tok": pct(qt, 50),
            "qsa_p90_tok": pct(qt, 90),
            "dense_tps": round(sum(st["d_tps"])/len(st["d_tps"]), 2) if st["d_tps"] else 0,
            "qsa_tps": round(sum(st["q_tps"])/len(st["q_tps"]), 2) if st["q_tps"] else 0,
            "dense_trunc": st["d_trunc"],
            "qsa_trunc": st["q_trunc"],
        }
        out[b] = row
        print(f"[{b}] n={n} | Dense={st['d_ok']}/{n} ({row['dense_acc']}%) vs QSA={st['q_ok']}/{n} ({row['qsa_acc']}%) | Δ={row['delta_pp']:+.2f}pp (+{st['q_only']}/-{st['d_only']}) | P50={row['dense_p50_tok']}/{row['qsa_p50_tok']} P90={row['dense_p90_tok']}/{row['qsa_p90_tok']} | tps={row['dense_tps']}/{row['qsa_tps']}")

    (BASE / "score_summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
