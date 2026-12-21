#!/usr/bin/env python3
"""
Distill Qwen4-style NoPE QSA Indexer Heads for all 13 global layers of Muse-Glimmer-1.5-30B.
Exact inference math match:
  k_raw = X @ W_k.T                                  [T, 128]
  k_blk = rms_norm(mean_pool_r4(k_raw), k_norm, 1e-5) [B, 128]  (NoPE!)
  q_idx = rms_norm((X @ W_q.T).view(T,4,128), q_norm, 1e-5)     (NoPE!)
  score = relu(q_idx @ k_blk.T).sum(dim=head)        [Q, B]
Teacher:
  Exact causal GQA-16 (32 Q heads, 2 KV heads, scale=1/sqrt(128)) attention mass
  summed over r=4 token blocks, averaged over all 32 heads, masked to strictly earlier blocks b < q//4.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.umask(0)

LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]
N_EMBD = 6656
HEAD_DIM = 128
N_HEAD_Q = 32
N_HEAD_KV = 2
N_IDX_H = 4
RATIO = 4
RMS_EPS = 1e-5


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x.float() * torch.rsqrt(var + eps)) * weight.float()


@torch.no_grad()
def compute_teacher_block_probs(
    q_f16: torch.Tensor,  # [T, 32, 128] on GPU
    k_f16: torch.Tensor,  # [T, 2, 128] on GPU
    q_indices: torch.Tensor,  # [Q] long on GPU
) -> torch.Tensor:
    """Returns exact teacher block attention distribution P [Q, B] over strictly earlier blocks b < q//4."""
    T = q_f16.shape[0]
    B = T // RATIO
    Q = q_indices.shape[0]
    scale = 1.0 / math.sqrt(HEAD_DIM)
    k_f32 = k_f16.float()  # [T, 2, 128]
    # Process in chunks of 256 queries to keep peak VRAM < 1 GB
    out = torch.empty((Q, B), dtype=torch.float32, device=q_f16.device)
    t_idx = torch.arange(T, device=q_f16.device)[None, :]  # [1, T]
    b_idx = torch.arange(B, device=q_f16.device)[None, :]  # [1, B]
    chunk = 256
    for s in range(0, Q, chunk):
        e = min(Q, s + chunk)
        qi = q_indices[s:e]  # [c]
        qs = q_f16[qi].float().view(e - s, N_HEAD_KV, N_HEAD_Q // N_HEAD_KV, HEAD_DIM)  # [c, 2, 16, 128]
        # logits: [c, 2, 16, T]
        logits = torch.einsum("cghd,tgd->cght", qs, k_f32) * scale
        causal = t_idx > qi[:, None]  # [c, T]
        logits.masked_fill_(causal[:, None, None, :], float("-inf"))
        probs = F.softmax(logits, dim=-1).mean(dim=(1, 2))  # [c, T]
        p_blk = probs.view(e - s, B, RATIO).sum(dim=-1)  # [c, B]
        # Mask out b >= qi // 4 (own block is always in tail_ids; top_k selects strictly earlier blocks)
        own = (qi // RATIO)[:, None]
        valid = b_idx < own
        p_blk = p_blk * valid.float()
        denom = p_blk.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        out[s:e] = p_blk / denom
    return out


class QSAHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_q = nn.Parameter(torch.empty(N_IDX_H * HEAD_DIM, N_EMBD))
        self.w_k = nn.Parameter(torch.empty(HEAD_DIM, N_EMBD))
        nn.init.xavier_uniform_(self.w_q)
        nn.init.xavier_uniform_(self.w_k)
        # Initialize norms smoothly so initial softmax has healthy gradients
        self.q_norm = nn.Parameter(torch.full((HEAD_DIM,), 0.25))
        self.k_norm = nn.Parameter(torch.full((HEAD_DIM,), 0.25))

    def forward_scores(self, x_f16: torch.Tensor, q_indices: torch.Tensor, leaky_slope: float = 0.0) -> torch.Tensor:
        T = x_f16.shape[0]
        B = T // RATIO
        # Project all K in fp32, pool in fp32
        k_raw = F.linear(x_f16.float(), self.w_k)  # [T, 128]
        k_blk = k_raw.view(B, RATIO, HEAD_DIM).mean(dim=1)
        k_blk = rms_norm(k_blk, self.k_norm)  # [B, 128]

        xq = x_f16[q_indices].float()
        q_idx = F.linear(xq, self.w_q).view(-1, N_IDX_H, HEAD_DIM)
        q_idx = rms_norm(q_idx, self.q_norm)  # [Q, 4, 128]

        # ReLU (or LeakyReLU during early warmup to prevent dead-head collapse) per head dot product, then sum
        dots = torch.einsum("qhd,bd->qhb", q_idx, k_blk)
        act = F.leaky_relu(dots, negative_slope=leaky_slope) if leaky_slope > 0.0 else F.relu(dots)
        scores = act.sum(dim=1)  # [Q, B]
        return scores


@torch.no_grad()
def evaluate_layer(head: QSAHead, x_val: torch.Tensor, q_val: torch.Tensor, k_val: torch.Tensor):
    T = x_val.shape[0]
    B = T // RATIO
    # Evaluate on queries in the second half (t >= T//2, >= 1024 candidate blocks)
    q_idx = torch.arange(T // 2, T, 4, device=x_val.device)
    p_true = compute_teacher_block_probs(q_val, k_val, q_idx)  # [Q, B]
    scores = head.forward_scores(x_val, q_idx)
    b_idx = torch.arange(B, device=x_val.device)[None, :]
    own = (q_idx // RATIO)[:, None]
    scores_masked = scores.masked_fill(b_idx >= own, -1e9)
    log_p = F.log_softmax(scores_masked, dim=-1)
    kl = (p_true * (torch.log(p_true.clamp_min(1e-12)) - log_p)).sum(dim=-1).mean().item()

    metrics = {"kl_val": round(kl, 5)}
    for k_blk in (64, 128, 256, 512):
        if k_blk < B // 2:
            topi = torch.topk(scores_masked, k=k_blk, dim=-1).indices
            mass = p_true.gather(1, topi).sum(dim=-1).mean().item()
            metrics[f"mass{k_blk}"] = round(mass, 4)
    return metrics


def load_doc_layer(cap_dir: Path, doc_id: int, il: int, tokens: int, device: torch.device):
    ddir = cap_dir / f"doc_{doc_id}"
    x = np.fromfile(ddir / f"{il}-x.f16", dtype=np.float16).reshape(tokens, N_EMBD)
    q = np.fromfile(ddir / f"{il}-q.f16", dtype=np.float16).reshape(tokens, N_HEAD_Q, HEAD_DIM)
    k = np.fromfile(ddir / f"{il}-k.f16", dtype=np.float16).reshape(tokens, N_HEAD_KV, HEAD_DIM)
    return (
        torch.from_numpy(x.copy()).to(device),
        torch.from_numpy(q.copy()).to(device),
        torch.from_numpy(k.copy()).to(device),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--q-batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--leaky-steps", type=int, default=300)
    ap.add_argument("--layers", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    cap_dir = Path(args.capture_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_layers = [int(x) for x in args.layers.split(",") if x.strip()] if args.layers else LAYERS

    meta = json.loads((cap_dir / "meta.json").read_text())
    docs = meta["docs"]
    assert len(docs) >= 2, "Need at least 2 docs (train + val)"
    train_docs = docs[:-1]
    val_doc = docs[-1]

    print(f"[DISTILL] layers={target_layers} | train_docs={len(train_docs)} val_doc={val_doc['id']} | steps={args.steps} lr={args.lr}")
    summary = {"layers": {}, "config": vars(args)}
    t_all = time.time()

    for il in target_layers:
        t0 = time.time()
        # Load all train docs + val doc for this single layer onto GPU (~800 MB total!)
        train_data = []
        for d in train_docs:
            x, q, k = load_doc_layer(cap_dir, d["id"], il, d["tokens"], device)
            # Precompute exact teacher block probs for a dense grid of queries (every 4th token from 256..T-1)
            q_grid = torch.arange(256, d["tokens"], 4, device=device)
            p_grid = compute_teacher_block_probs(q, k, q_grid)  # [G, B]
            train_data.append((x, q_grid, p_grid, d["tokens"] // RATIO))
            del q, k

        x_val, q_val, k_val = load_doc_layer(cap_dir, val_doc["id"], il, val_doc["tokens"], device)

        head = QSAHead().to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)

        b_idx_cache = {}
        for step in range(1, args.steps + 1):
            # Linear warmup then cosine decay
            if step <= args.warmup:
                lr_cur = args.lr * (step / max(1, args.warmup))
            else:
                prog = (step - args.warmup) / max(1, args.steps - args.warmup)
                lr_cur = 1e-4 + 0.5 * (args.lr - 1e-4) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr_cur

            di = step % len(train_data)
            x, q_grid, p_grid, B = train_data[di]
            if B not in b_idx_cache:
                b_idx_cache[B] = torch.arange(B, device=device)[None, :]
            b_idx = b_idx_cache[B]

            perm = torch.randint(0, q_grid.shape[0], (args.q_batch,), device=device)
            qi = q_grid[perm]
            pt = p_grid[perm]  # [Q, B]

            slope = 0.05 * max(0.0, 1.0 - step / max(1, args.leaky_steps)) if step <= args.leaky_steps else 0.0
            scores = head.forward_scores(x, qi, leaky_slope=slope)
            own = (qi // RATIO)[:, None]
            scores_masked = scores.masked_fill(b_idx >= own, -1e9)
            log_p = F.log_softmax(scores_masked, dim=-1)
            # Forward KL(P_teacher || P_student) up to constant H(P_teacher)
            loss = (pt * (torch.log(pt.clamp_min(1e-12)) - log_p)).sum(dim=-1).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()

        metrics = evaluate_layer(head, x_val, q_val, k_val)
        dt = time.time() - t0
        metrics["train_sec"] = round(dt, 2)
        summary["layers"][str(il)] = metrics

        # Export exact ggml row-major float32 files:
        #   query:      [512, 6656] -> ne[0]=6656, ne[1]=512
        #   key:        [128, 6656] -> ne[0]=6656, ne[1]=128
        #   query_norm: [128]
        #   key_norm:   [128]
        head.w_q.detach().float().cpu().numpy().astype("<f4").tofile(out_dir / f"{il}-query.f32")
        head.w_k.detach().float().cpu().numpy().astype("<f4").tofile(out_dir / f"{il}-key.f32")
        head.q_norm.detach().float().cpu().numpy().astype("<f4").tofile(out_dir / f"{il}-query_norm.f32")
        head.k_norm.detach().float().cpu().numpy().astype("<f4").tofile(out_dir / f"{il}-key_norm.f32")

        print(f"[LAYER {il:2d}] kl_val={metrics['kl_val']:.4f} | mass128={metrics.get('mass128',0):.4f} "
              f"mass256={metrics.get('mass256',0):.4f} mass512={metrics.get('mass512',0):.4f} | {dt:.1f}s", flush=True)

        del train_data, x_val, q_val, k_val, head, opt
        torch.cuda.empty_cache()

    avg_kl = float(np.mean([v["kl_val"] for v in summary["layers"].values()]))
    avg_m512 = float(np.mean([v["mass512"] for v in summary["layers"].values()]))
    avg_m256 = float(np.mean([v["mass256"] for v in summary["layers"].values()]))
    summary["mean_kl_val"] = round(avg_kl, 5)
    summary["mean_mass512"] = round(avg_m512, 4)
    summary["mean_mass256"] = round(avg_m256, 4)
    summary["total_sec"] = round(time.time() - t_all, 2)
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2))
    print(f"[DONE] mean_kl_val={avg_kl:.4f} | mean_mass256={avg_m256:.4f} | mean_mass512={avg_m512:.4f} | total={summary['total_sec']}s")


if __name__ == "__main__":
    main()
