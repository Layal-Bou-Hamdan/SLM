#!/usr/bin/env python3
"""
Estimate the predictive value of upper incidence for k-simplex walks.

This diagnostic supports the "higher-order information matters" claim:
compare the one-step law induced by the full k-walk against the law induced
after ablating B_{k+1}.  Evaluation samples always come from the full walk.

Example:
  python <script> \
    --data_dir out/texas/split/train_complex_k1 \
    --level 1 --train_batches 500 --eval_batches 300
"""

import argparse
import copy
import csv
import os
import sys
import time
from typing import Dict, Tuple

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.slm_randomwalk import MultiKRandomWalkBatcher
from src.slm_utils import load_D_list


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument(
        "--level",
        type=int,
        default=1,
        help="k level whose next-state law is evaluated.",
    )
    p.add_argument(
        "--kmax",
        type=int,
        default=0,
        help="Highest simplex level to load. 0 means level+1, so k=1 "
        "uses D_k1,D_k2 and matches the usual [k0,k1,k2] runs.",
    )
    p.add_argument("--seq_len", type=int, default=64)
    p.add_argument("--batch_tokens", type=int, default=8192)
    p.add_argument("--train_batches", type=int, default=500)
    p.add_argument("--eval_batches", type=int, default=300)
    p.add_argument("--max_train_pairs", type=int, default=200000)
    p.add_argument("--max_eval_pairs", type=int, default=50000)
    p.add_argument(
        "--alpha",
        type=float,
        default=1e-3,
        help="Additive smoothing for empirical transition rows.",
    )
    p.add_argument(
        "--oriented",
        type=int,
        default=1,
        choices=[0, 1],
        help="Use oriented k-simplex states for k>=1.",
    )
    p.add_argument("--restart_prob", type=float, default=0.15)
    p.add_argument("--max_stay_frac", type=float, default=0.5)
    p.add_argument(
        "--geom_alpha",
        type=float,
        nargs=4,
        default=None,
        metavar=("A1", "A2", "A3", "A4"),
        help="Optional random-walk geom_alpha override.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--csv_out", default="", help="Optional path for a one-row CSV result file."
    )
    p.add_argument(
        "--dataset", default="", help="Optional dataset label stored in --csv_out."
    )
    return p.parse_args()


def infer_n_k(D_list) -> np.ndarray:
    if not D_list or D_list[0] is None:
        raise ValueError("D_k1.npz is required to infer n_k.")
    n_k = [int(D_list[0].shape[0])]
    for D in D_list:
        if D is None:
            n_k.append(0)
        else:
            n_k.append(int(D.shape[1]))
    return np.asarray(n_k, dtype=np.int64)


def offsets_from_nk(n_k: np.ndarray) -> np.ndarray:
    offs = np.zeros(len(n_k), dtype=np.int64)
    if len(n_k) > 1:
        offs[1:] = np.cumsum(n_k[:-1])
    return offs


def ablate_upper_incidence(D_list, level: int):
    """
    Theory-matched ablation: keep the same B_{k+1} shape but set all entries to zero.
    This preserves the state dimensions and removes only upper incidence.
    """
    D_ab = copy.copy(D_list)

    if level >= len(D_ab) or D_ab[level] is None:
        raise ValueError(f"No B_{level + 1} available to ablate.")

    B = D_ab[level]
    D_ab[level] = sp.csr_matrix(B.shape, dtype=B.dtype)

    return D_ab


def copy_simplex_weights(batcher):
    return {
        int(k): np.asarray(w, dtype=np.float64).copy()
        for k, w in batcher._w_simp.items()
    }


def make_batcher(
    D_list,
    n_k: np.ndarray,
    offs: np.ndarray,
    *,
    level: int,
    reset_id: int,
    args: argparse.Namespace,
    seed: int,
    fixed_simplex_weights=None,
):
    return MultiKRandomWalkBatcher(
        D_list=D_list,
        n_k=n_k,
        offs=offs,
        seq_len=int(args.seq_len),
        batch_tokens=int(args.batch_tokens),
        device=torch.device(args.device),
        reset_id=int(reset_id),
        seed=int(seed),
        k_choices=[int(level)],
        restart_prob=float(args.restart_prob),
        root_sampling="stratified_level",
        max_stay_frac=float(args.max_stay_frac),
        enable_k2_extension=True,
        geom_alpha=args.geom_alpha,
        fixed_simplex_weights=fixed_simplex_weights,
    )


def state_id(
    local: np.ndarray, orient: np.ndarray, n_simplex: int, oriented: bool
) -> np.ndarray:
    local = np.asarray(local, dtype=np.int64)
    if not oriented:
        return local
    orient = np.asarray(orient, dtype=np.int64)
    neg = (orient < 0).astype(np.int64)
    return local * 2 + neg


def collect_transitions(
    batcher,
    *,
    level: int,
    offset: int,
    n_simplex: int,
    n_batches: int,
    max_pairs: int,
    oriented: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    src_all = []
    tgt_all = []
    for b in range(int(n_batches)):
        batch = batcher.next_batch()
        ids = batch.input_ids.cpu().numpy()
        lv = batch.levels.cpu().numpy()
        ori = getattr(batch, "orients", None)
        if ori is None:
            ori_np = np.ones_like(ids, dtype=np.int64)
        else:
            ori_np = ori.cpu().numpy()

        src_gid = ids[:, :-1]
        tgt_gid = ids[:, 1:]
        src_lvl = lv[:, :-1]
        tgt_lvl = lv[:, 1:]
        src_ori = ori_np[:, :-1]
        tgt_ori = ori_np[:, 1:]

        src_local = src_gid - int(offset)
        tgt_local = tgt_gid - int(offset)
        valid = (
            (src_lvl == int(level))
            & (tgt_lvl == int(level))
            & (src_local >= 0)
            & (src_local < int(n_simplex))
            & (tgt_local >= 0)
            & (tgt_local < int(n_simplex))
        )
        if np.any(valid):
            src_state = state_id(src_local[valid], src_ori[valid], n_simplex, oriented)
            tgt_state = state_id(tgt_local[valid], tgt_ori[valid], n_simplex, oriented)
            src_all.append(src_state.astype(np.int64, copy=False))
            tgt_all.append(tgt_state.astype(np.int64, copy=False))

        if sum(x.size for x in tgt_all) >= int(max_pairs):
            break

    if not tgt_all:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    src = np.concatenate(src_all)
    tgt = np.concatenate(tgt_all)
    if src.size > int(max_pairs):
        rng = np.random.default_rng(12345)
        keep = rng.choice(src.size, int(max_pairs), replace=False)
        src = src[keep]
        tgt = tgt[keep]
    return src, tgt


def train_counts_sparse(src: np.ndarray, tgt: np.ndarray, n_states: int):
    """Build sparse CSR counts matrix — O(nnz) memory, safe for large state spaces."""
    data = np.ones(len(src), dtype=np.float64)
    mat = sp.coo_matrix(
        (data, (src.astype(np.int32), tgt.astype(np.int32))),
        shape=(int(n_states), int(n_states)),
    )
    return mat.tocsr()


def _csr_lookup_dict(csr) -> dict:
    """Build {(row, col): value} from CSR. O(nnz) build, O(1) lookup."""
    coo = csr.tocoo()
    return {(int(r), int(c)): float(v) for r, c, v in zip(coo.row, coo.col, coo.data)}


def nll_from_counts(
    counts,
    src: np.ndarray,
    tgt: np.ndarray,
    *,
    alpha: float,
) -> Dict[str, float]:
    n_states = counts.shape[0]
    row_sums = np.asarray(counts.sum(axis=1), dtype=np.float64).ravel()
    lookup = _csr_lookup_dict(counts)
    counts_ev = np.array(
        [lookup.get((int(s), int(t)), 0.0) for s, t in zip(src, tgt)],
        dtype=np.float64,
    )
    row_sums_ev = row_sums[src]
    denom = row_sums_ev + float(alpha) * n_states
    p = (counts_ev + float(alpha)) / np.maximum(denom, 1e-300)
    logp = np.log(np.maximum(p, 1e-300))
    nll = float(-logp.mean())
    return {
        "nll": nll,
        "ppl": float(np.exp(min(nll, 50.0))),
        "mean_prob": float(p.mean()),
        "unseen_rate": float((counts_ev <= 0).mean()),
    }


def hit_at_1(counts, src: np.ndarray, tgt: np.ndarray, *, alpha: float) -> float:

    csr = counts
    unique_src = np.unique(src)
    best_tgt = {}
    for s in unique_src.tolist():
        rs, re = int(csr.indptr[s]), int(csr.indptr[s + 1])
        if re > rs:
            best_tgt[s] = int(csr.indices[rs + int(csr.data[rs:re].argmax())])
        else:
            best_tgt[s] = -1
    best_arr = np.array([best_tgt.get(int(s), -1) for s in src], dtype=np.int64)
    return float((best_arr == tgt).mean())


def weighted_row_kl(
    p_counts,
    q_counts,
    src_eval: np.ndarray,
    *,
    alpha: float,
) -> float:
    """Row-weighted KL(P||Q), summed only over rows appearing in src_eval.

    For large sparse state spaces this approximates the full KL because the
    contribution from rows not visited in evaluation is zero by construction.
    """
    n_states = p_counts.shape[0]
    unique_rows, row_cnts = np.unique(src_eval, return_counts=True)
    total = float(row_cnts.sum())
    if total <= 0:
        return float("nan")

    p_row_sums = np.asarray(p_counts.sum(axis=1), dtype=np.float64).ravel()
    q_row_sums = np.asarray(q_counts.sum(axis=1), dtype=np.float64).ravel()

    kl_total = 0.0
    for row, wt in zip(unique_rows.tolist(), row_cnts.tolist()):
        w = wt / total

        p_start, p_end = p_counts.indptr[row], p_counts.indptr[row + 1]
        q_start, q_end = q_counts.indptr[row], q_counts.indptr[row + 1]
        p_cols = set(p_counts.indices[p_start:p_end].tolist())
        q_cols = set(q_counts.indices[q_start:q_end].tolist())
        union_cols = p_cols | q_cols
        if not union_cols:
            continue
        p_denom = p_row_sums[row] + alpha * n_states
        q_denom = q_row_sums[row] + alpha * n_states
        kl_row = 0.0
        for c in union_cols:
            p_c = (float(p_counts[row, c]) + alpha) / max(p_denom, 1e-300)
            q_c = (float(q_counts[row, c]) + alpha) / max(q_denom, 1e-300)
            kl_row += p_c * (np.log(max(p_c, 1e-300)) - np.log(max(q_c, 1e-300)))
        kl_total += w * kl_row
    return float(kl_total)


def describe_upper(D_list, level: int) -> str:
    if level >= len(D_list) or D_list[level] is None:
        return "none"
    B = D_list[level]
    row_deg = np.asarray(abs(B).sum(axis=1), dtype=np.float64).ravel()
    return (
        f"B_{level + 1} shape={B.shape} nnz={B.nnz} "
        f"upper_deg mean={row_deg.mean():.3f} max={row_deg.max():.0f} "
        f"nonzero={int((row_deg > 0).sum())}/{row_deg.size}"
    )


def main() -> None:
    args = parse_args()
    kmax = int(args.kmax) if int(args.kmax) > 0 else int(args.level) + 1
    D_list = load_D_list(args.data_dir, kmax=kmax)
    n_k = infer_n_k(D_list)
    if args.level < 1:
        raise SystemExit("--level must be >=1 for an upper-incidence gap experiment.")
    if args.level >= len(n_k):
        raise SystemExit(f"--level {args.level} out of range for n_k={n_k.tolist()}")
    if args.level >= len(D_list) or D_list[args.level] is None:
        raise SystemExit(
            f"No upper incidence B_{args.level + 1} found in {args.data_dir}; "
            "there is no B_{k+1} to ablate for this level."
        )

    offs = offsets_from_nk(n_k)
    reset_id = int(n_k.sum())
    n_simplex = int(n_k[args.level])
    n_states = n_simplex * (2 if bool(args.oriented) and args.level >= 1 else 1)

    log(f"data_dir={args.data_dir}")
    log(f"n_k={n_k.tolist()} offs={offs.tolist()} reset_id={reset_id}")
    log(
        f"level={args.level} n_simplex={n_simplex} n_states={n_states} oriented={args.oriented}"
    )
    log(f"upper incidence: {describe_upper(D_list, args.level)}")

    D_abl = ablate_upper_incidence(D_list, args.level)

    log("Building full walker...")
    full_train = make_batcher(
        D_list,
        n_k,
        offs,
        level=args.level,
        reset_id=reset_id,
        args=args,
        seed=args.seed,
    )

    fixed_w = copy_simplex_weights(full_train)

    full_eval = make_batcher(
        D_list,
        n_k,
        offs,
        level=args.level,
        reset_id=reset_id,
        args=args,
        seed=args.seed + 999,
        fixed_simplex_weights=fixed_w,
    )
    log("Building theory-matched upper-ablated walker...")
    abl_train = make_batcher(
        D_abl,
        n_k,
        offs,
        level=args.level,
        reset_id=reset_id,
        args=args,
        seed=args.seed + 17,
        fixed_simplex_weights=fixed_w,
    )

    log("Collecting full-walk train transitions...")
    full_src_tr, full_tgt_tr = collect_transitions(
        full_train,
        level=args.level,
        offset=int(offs[args.level]),
        n_simplex=n_simplex,
        n_batches=args.train_batches,
        max_pairs=args.max_train_pairs,
        oriented=bool(args.oriented),
    )
    log(f"  full train pairs={full_tgt_tr.size}")

    log("Collecting upper-ablated train transitions...")
    abl_src_tr, abl_tgt_tr = collect_transitions(
        abl_train,
        level=args.level,
        offset=int(offs[args.level]),
        n_simplex=n_simplex,
        n_batches=args.train_batches,
        max_pairs=args.max_train_pairs,
        oriented=bool(args.oriented),
    )
    log(f"  upper-ablated train pairs={abl_tgt_tr.size}")

    log("Collecting full-walk evaluation transitions...")
    src_ev, tgt_ev = collect_transitions(
        full_eval,
        level=args.level,
        offset=int(offs[args.level]),
        n_simplex=n_simplex,
        n_batches=args.eval_batches,
        max_pairs=args.max_eval_pairs,
        oriented=bool(args.oriented),
    )
    log(f"  eval pairs={tgt_ev.size}")

    if min(full_tgt_tr.size, abl_tgt_tr.size, tgt_ev.size) == 0:
        raise SystemExit(
            "No transitions collected; try larger --batch_tokens/--*_batches."
        )

    log(f"Building sparse count matrices (n_states={n_states})...")
    full_counts = train_counts_sparse(full_src_tr, full_tgt_tr, n_states)
    abl_counts = train_counts_sparse(abl_src_tr, abl_tgt_tr, n_states)
    log(f"  full_counts nnz={full_counts.nnz}  ablated_counts nnz={abl_counts.nnz}")

    m_full = nll_from_counts(full_counts, src_ev, tgt_ev, alpha=args.alpha)
    m_abl = nll_from_counts(abl_counts, src_ev, tgt_ev, alpha=args.alpha)
    delta = m_abl["nll"] - m_full["nll"]
    kl = weighted_row_kl(full_counts, abl_counts, src_ev, alpha=args.alpha)

    h_full = hit_at_1(full_counts, src_ev, tgt_ev, alpha=args.alpha)
    h_abl = hit_at_1(abl_counts, src_ev, tgt_ev, alpha=args.alpha)

    print()
    print("=" * 78)
    print(f"UPPER-INCIDENCE PREDICTION GAP  k={args.level}")
    print("=" * 78)
    print(
        f"full_k_walk       NLL={m_full['nll']:.4f}  PPL={m_full['ppl']:.4f}  "
        f"Hit@1={h_full:.4f}  unseen={m_full['unseen_rate']:.4f}"
    )
    print(
        f"upper_ablated     NLL={m_abl['nll']:.4f}  PPL={m_abl['ppl']:.4f}  "
        f"Hit@1={h_abl:.4f}  unseen={m_abl['unseen_rate']:.4f}"
    )
    print(
        f"gap lower-full    dNLL={delta:.4f}  weighted_row_KL(full||ablated)={kl:.4f}"
    )
    print("=" * 78)
    print()

    if args.csv_out:
        out_path = os.path.abspath(args.csv_out)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        row = {
            "dataset": args.dataset
            or os.path.basename(os.path.dirname(os.path.dirname(args.data_dir))),
            "data_dir": args.data_dir,
            "level": int(args.level),
            "n_k": int(n_simplex),
            "n_k_plus_1": int(D_list[args.level].shape[1]),
            "upper_coverage": float(
                (np.asarray(abs(D_list[args.level]).sum(axis=1)).ravel() > 0).mean()
            ),
            "oriented": int(args.oriented),
            "train_pairs_full": int(full_tgt_tr.size),
            "train_pairs_upper_ablated": int(abl_tgt_tr.size),
            "eval_pairs": int(tgt_ev.size),
            "full_nll": m_full["nll"],
            "full_ppl": m_full["ppl"],
            "full_hit1": h_full,
            "full_unseen": m_full["unseen_rate"],
            "upper_ablated_nll": m_abl["nll"],
            "upper_ablated_ppl": m_abl["ppl"],
            "upper_ablated_hit1": h_abl,
            "upper_ablated_unseen": m_abl["unseen_rate"],
            "delta_nll": delta,
            "weighted_row_kl": kl,
            "alpha": float(args.alpha),
            "seed": int(args.seed),
        }
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        log(f"Wrote CSV: {out_path}")

    if delta > 0:
        log(
            "Result: positive gap; upper incidence carries predictive information for this walk."
        )
    else:
        log("Result: no positive NLL gap at this sample size/configuration.")


if __name__ == "__main__":
    main()
