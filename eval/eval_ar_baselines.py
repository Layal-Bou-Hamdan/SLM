"""Shared sequence sampling and ranking for all autoregressive models."""


import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _seq_is_val(
    ids_cpu: torch.Tensor, val_split_mod: int = 10, val_split_idx: int = 0
) -> np.ndarray:
    """Replicate SLM's val split hash (val_split_unit=sequence) on a batch of input_ids [B, T].
    Returns bool array of shape [B]: True if sequence belongs to val split."""
    if val_split_mod <= 1:
        return np.zeros(ids_cpu.shape[0], dtype=bool)
    x = ids_cpu[:, : min(16, ids_cpu.shape[1])].clamp_min(0).long()
    B = x.shape[0]
    h = torch.full((B,), 2166136261, dtype=torch.long)
    for j in range(x.shape[1]):
        h = (h ^ (x[:, j] + 1)).bitwise_and(0x7FFFFFFF)
        h = (h * 16777619).bitwise_and(0x7FFFFFFF)
    return (h.remainder(val_split_mod) == val_split_idx).numpy()


def collect_level_sequences(
    batcher,
    level_k: int,
    ctx_len: int,
    offset: int,
    n_simplex: int,
    n_batches: int,
    max_pairs: int,
    split_mode: str = "all",
    val_split_mod: int = 10,
    val_split_idx: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect full-walk (ctx, tgt) pairs whose target is in level_k.

    split_mode:
      "all"   – original behaviour, no filtering (default)
      "train" – exclude val sequences (same as SLM train_exclude_val_split=1)
      "val"   – only val sequences (same split SLM never trained on)
    """
    ctx_gids_l, ctx_lvls_l, ctx_ors_l, tgt_gids_l = [], [], [], []
    log(
        f"  Collecting target k={level_k} pairs ({n_batches} batches, ctx_len={ctx_len}, split={split_mode})…"
    )
    for _ in range(n_batches):
        batch = batcher.next_batch()
        ids_cpu = batch.input_ids.cpu()
        lvl_cpu = batch.levels.cpu()
        ors_cpu = getattr(batch, "orients", None)
        if ors_cpu is not None:
            ors_cpu = ors_cpu.cpu()
        B, T = ids_cpu.shape

        if split_mode != "all":
            is_val = _seq_is_val(ids_cpu, val_split_mod, val_split_idx)
        else:
            is_val = None

        for b in range(B):
            if is_val is not None:
                if split_mode == "val" and not is_val[b]:
                    continue
                if split_mode == "train" and is_val[b]:
                    continue
            lv = lvl_cpu[b]
            gi = ids_cpu[b]
            ori = ors_cpu[b] if ors_cpu is not None else None
            for t in range(ctx_len, T):
                if int(lv[t]) != int(level_k):
                    continue
                tgt_gid = int(gi[t])
                tgt_local = tgt_gid - int(offset)
                if 0 <= tgt_local < int(n_simplex):
                    ctx_gids_l.append(gi[t - ctx_len : t].tolist())
                    ctx_lvls_l.append(lv[t - ctx_len : t].tolist())
                    ctx_ors_l.append(
                        ori[t - ctx_len : t].tolist()
                        if ori is not None
                        else [1] * ctx_len
                    )
                    tgt_gids_l.append(tgt_gid)
        if len(tgt_gids_l) >= max_pairs:
            break

    N = len(tgt_gids_l)
    log(f"  Collected {N} target-k={level_k} pairs (split={split_mode})")
    if N < 100:
        return None, None, None, None
    if N > max_pairs:
        rng = np.random.default_rng(42)
        idx = rng.choice(N, max_pairs, replace=False)
        ctx_gids_l = [ctx_gids_l[i] for i in idx]
        ctx_lvls_l = [ctx_lvls_l[i] for i in idx]
        ctx_ors_l = [ctx_ors_l[i] for i in idx]
        tgt_gids_l = [tgt_gids_l[i] for i in idx]
    return (
        np.array(ctx_gids_l, dtype=np.int64),
        np.array(ctx_lvls_l, dtype=np.int64),
        np.array(ctx_ors_l, dtype=np.int64),
        np.array(tgt_gids_l, dtype=np.int64),
    )


def rank_metrics(pos_scores: np.ndarray, neg_scores: np.ndarray) -> Dict[str, float]:
    better = (neg_scores > pos_scores[:, None]).sum(axis=1)
    ranks = better + 1
    n_neg = neg_scores.shape[1]
    return {
        "auc": float((1.0 - better / float(n_neg)).mean()),
        "mrr": float((1.0 / ranks).mean()),
        "hit1": float((ranks == 1).mean()),
        "hit5": float((ranks <= 5).mean()),
        "hit10": float((ranks <= 10).mean()),
    }


@torch.no_grad()
def _slm_last_hidden(model, inp, lvl, ori, lengths: Optional[torch.Tensor] = None):
    h = model(inp, lvl, orients=ori)
    if lengths is None:
        return h[:, -1, :].float()
    idx = (lengths.to(device=h.device, dtype=torch.long) - 1).clamp(0, h.size(1) - 1)
    return h[torch.arange(h.size(0), device=h.device), idx, :].float()


def _slm_level_logits(
    model, h_last: torch.Tensor, offset: int, n_simplex: int
) -> torch.Tensor:
    lo = int(offset)
    hi = int(offset + n_simplex)
    W = model.out.weight[lo:hi]
    b = (
        model.out.bias[lo:hi]
        if getattr(model.out, "bias", None) is not None
        else None
    )
    return torch.nn.functional.linear(h_last.to(dtype=W.dtype), W, b).float()


@torch.no_grad()
def score_ar(
    model,
    ctx_gids,
    ctx_lvls,
    ctx_ors,
    tgt_gids,
    offset: int,
    n_simplex: int,
    device,
    batch_size: int = 32,
    n_neg: int = 50,
    seed: int = 0,
    neg_local: Optional[np.ndarray] = None,
    ctx_lens: Optional[np.ndarray] = None,
):
    model.eval()
    rng = np.random.default_rng(seed)
    pos_l, neg_l = [], []
    N = int(ctx_gids.shape[0])
    for i in range(0, N, batch_size):
        sl = slice(i, min(i + batch_size, N))
        B = sl.stop - sl.start
        inp = torch.tensor(ctx_gids[sl], dtype=torch.long, device=device)
        lvl = torch.tensor(ctx_lvls[sl], dtype=torch.long, device=device)
        ori = torch.tensor(ctx_ors[sl], dtype=torch.long, device=device)
        tgt = torch.tensor(tgt_gids[sl], dtype=torch.long, device=device)
        lens = (
            torch.tensor(ctx_lens[sl], dtype=torch.long, device=device)
            if ctx_lens is not None
            else None
        )
        h_last = _slm_last_hidden(model, inp, lvl, ori, lengths=lens)
        logits = _slm_level_logits(model, h_last, offset, n_simplex)
        tgt_local = (tgt - int(offset)).to(torch.long)
        pos_l.append(logits.gather(1, tgt_local.unsqueeze(1)).squeeze(1).cpu())
        if neg_local is None:
            neg_local_b = rng.integers(0, n_simplex, size=(B, n_neg))
        else:
            neg_local_b = neg_local[sl]
        neg_idx = torch.from_numpy(neg_local_b).long().to(device)
        neg_l.append(logits.gather(1, neg_idx).cpu())
    return torch.cat(pos_l).numpy(), torch.cat(neg_l, dim=0).numpy()
