#!/usr/bin/env python3
"""
Evaluate multi-level coface prediction for SLM checkpoints.

For each simplicial level k in {0, 1, 2}:
  Task: predict held-out (k+1)-simplices, i.e. identify which pairs of
  k-simplices are upper-adjacent (share a (k+1)-coface).

    k=0  node pairs from held-out edges           (D_k1)
    k=1  edge pairs from held-out triangles       (D_k2)
    k=2  triangle pairs from held-out tetrahedra  (D_k3)

Baselines at each level:
  common_cofaces / jaccard / adamic_adar  structural upper adjacency
  node2vec_k{k}                           Node2Vec on upper-adj graph
  gae_k{k}                                GCN autoencoder
                                            k=0: X_k0 node features
                                            k>0: X_k0 aggregated up the boundary

SLM probes at each level:
  slm_static_k{k}    tok.weight entries (no walk context)
  slm_walk_k{k}      level-k-restricted walk (level_prob_floor={k:1.0})
                       pool hidden states at level k
  slm_mixedwalk_k{k} mixed-level walks (training-like level distribution)
                       pool only level-k hidden states

Additional k=1 diagnostic (training-objective aligned, in-sample):
  edge_seq/ar        AR next-edge prediction using walk prefixes
                      NOTE: walks are drawn from the full complex (not a held-out
                      split), so this is an in-sample diagnostic aligned with the
                      training objective, not a held-out generalisation metric.

Usage:
    python <script> --ckpt out/coauthor_cs/causal/best.pt
    python <script> --ckpt out/coauthor_physics/causal/best.pt \\
        --levels 0 1 2 --n_walk_batches 1000 --n_ar_batches 1000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="out/coauthor_cs/causal/best.pt")
    p.add_argument("--data_dir", default="out/coauthor_cs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--val_frac", type=float, default=0.05)
    p.add_argument("--test_frac", type=float, default=0.10)
    p.add_argument("--neg_ratio", type=int, default=1)
    p.add_argument(
        "--levels",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        help="Which simplicial levels to evaluate (default: 0 1 2)",
    )

    p.add_argument(
        "--n_walk_batches",
        type=int,
        default=200,
        help="Walk batches per level for SLM embedding extraction",
    )
    p.add_argument("--skip_walk", action="store_true")
    p.add_argument(
        "--mixed_walk_coverage",
        type=float,
        default=1.0,
        help="For SLM mixedwalk embeddings, keep sampling until this "
        "fraction of target-level simplices is visited, subject "
        "to --mixed_walk_max_mult (default: 1.0 = all covered).",
    )
    p.add_argument(
        "--mixed_walk_max_mult",
        type=int,
        default=5,
        help="Mixedwalk coverage cap as a multiple of --n_walk_batches. "
        "Any still-missing embeddings are filled from tok.weight.",
    )
    p.add_argument(
        "--skip_mixedwalk",
        action="store_true",
        help="Skip training-like mixed-level SLM walk embeddings while "
        "keeping tok.weight and level-restricted walk probes.",
    )
    p.add_argument(
        "--eval_k0_no_stay",
        type=int,
        choices=[0, 1],
        default=None,
        help="Override checkpoint k0_no_stay for eval walk extraction. "
        "Default: use checkpoint value. Use 0 for old evaluator "
        "compatibility.",
    )
    p.add_argument(
        "--precompute_embeddings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Precompute learned embeddings once at the base seed and "
        "reuse them across probe seeds (default). Use "
        "--no-precompute-embeddings to recompute per seed.",
    )
    p.add_argument(
        "--recompute_embeddings_per_seed",
        action="store_true",
        help="Alias for --no-precompute-embeddings; matches the old "
        "eval_link_prediction.py multi-seed protocol.",
    )

    p.add_argument("--skip_node2vec", action="store_true")
    p.add_argument("--n2v_epochs", type=int, default=20)

    p.add_argument("--skip_gae", action="store_true")
    p.add_argument("--gae_hidden", type=int, default=256)
    p.add_argument("--gae_out_dim", type=int, default=64)
    p.add_argument("--gae_epochs", type=int, default=300)
    p.add_argument("--gae_lr", type=float, default=0.01)
    p.add_argument(
        "--gae_max_n",
        type=int,
        default=5_000_000,
        help="Skip GAE if n_k_simplices exceeds this (too slow)",
    )

    p.add_argument("--skip_feat_cosine", action="store_true")
    p.add_argument(
        "--no_feat",
        action="store_true",
        help="Structure-only mode: skip feat_cosine and run GAE with "
        "random-init features (no X_k0).",
    )

    p.add_argument(
        "--max_train_pairs",
        type=int,
        default=200_000,
        help="Cap training pairs per level (subsample if larger)",
    )
    p.add_argument(
        "--max_test_pairs",
        type=int,
        default=50_000,
        help="Cap test set per level (subsample if larger)",
    )

    p.add_argument(
        "--skip_ar", action="store_true", help="Skip k=1 AR next-edge prediction"
    )
    p.add_argument("--n_ar_batches", type=int, default=200)
    p.add_argument(
        "--ar_ctx_len",
        type=int,
        default=32,
        help="Context length (# tokens before target) for AR next-simplex eval",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--split_dir",
        default=None,
        help="Pre-split directory produced by prepare_splits.py. "
        "When given, train/val/test pairs are loaded from "
        "D_k{k+1}_{train,val,test}.npz instead of splitting "
        "the full D on the fly. All baselines share the same "
        "fixed split. Use with --data_dir pointing to the "
        "FULL complex (for vocab size / feature computation).",
    )
    p.add_argument(
        "--train_complex_dir",
        default=None,
        help="train_complex_k{k}/ directory produced by prepare_splits.py. "
        "Used to load the SLM checkpoint (correct vocab) and to "
        "build the walk batcher. If omitted and --split_dir is "
        "given, auto-derived as <split_dir>/train_complex_k{k} "
        "for each evaluated level. Ignored if no --split_dir.",
    )
    p.add_argument(
        "--ckpt_mlm",
        default=None,
        help="Second SLM checkpoint (MLM best.pt). When given, both "
        "--ckpt and --ckpt_mlm are evaluated and labelled by their "
        "saved objective (slm_ar / slm_sgns / slm_mlm).",
    )

    p.add_argument("--skip_s2v", action="store_true")
    p.add_argument("--s2v_walks_per_simplex", type=int, default=10)
    p.add_argument("--s2v_seq_len", type=int, default=80)
    p.add_argument("--s2v_w2v_epochs", type=int, default=10)
    p.add_argument("--s2v_w2v_workers", type=int, default=1)
    p.add_argument(
        "--s2v_max_corpus",
        type=int,
        default=0,
        help="Cap corpus to this many sequences before W2V training (0=no cap). "
        "Use ~50000 for large graphs to avoid long single-threaded runs.",
    )
    p.add_argument(
        "--s2v_max_n",
        type=int,
        default=50_000,
        help="Skip Simplex2Vec when n_k > this (CPU Word2Vec too slow)",
    )
    p.add_argument(
        "--n2v_max_n", type=int, default=200_000, help="Skip Node2Vec when n_k > this"
    )

    p.add_argument(
        "--n_seeds",
        type=int,
        default=1,
        help="Number of random seeds to average over. Each run uses "
        "seed=args.seed+i. Mean ± std reported across seeds. "
        "Useful for small graphs (e.g. Texas) where stochastic "
        "methods (S2V, Node2Vec) have high variance.",
    )
    p.add_argument(
        "--results_tag",
        default="",
        help="Optional suffix appended to saved CSV filenames so "
        "multiple ablation evals don't overwrite each other.",
    )
    return p.parse_args()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _face_matrix(D: sp.spmatrix) -> Tuple[np.ndarray, int]:
    """
    Given D_{k+1} of shape (n_k, n_{k+1}), extract face matrix.

    Returns:
        face_matrix  [n_{k+1}, d]  — face (k-simplex) indices per (k+1)-simplex
        d            int           — faces per (k+1)-simplex (k+2 for simplicial)
    """
    D_abs = abs(D).tocsc()
    D_abs.sort_indices()
    col_deg = D_abs.indptr[1:] - D_abs.indptr[:-1]
    d = int(col_deg[0])
    assert (col_deg == d).all(), (
        f"Non-uniform column degrees in D: expected {d} everywhere, got range "
        f"[{col_deg.min()}, {col_deg.max()}]"
    )
    n_kp1 = D_abs.shape[1]

    base = D_abs.indptr[:-1]
    face_matrix = np.column_stack([D_abs.indices[base + i] for i in range(d)]).astype(
        np.int64
    )
    return face_matrix, d


def _pairs_hash(pairs: np.ndarray, n: int) -> np.ndarray:
    """Encode sorted pairs [M, 2] (a<=b) as int64 scalar: a*n + b."""
    return pairs[:, 0].astype(np.int64) * n + pairs[:, 1].astype(np.int64)


def split_by_simplex(
    D: sp.spmatrix,
    val_frac: float,
    test_frac: float,
    neg_ratio: int,
    seed: int,
    max_test: int = 50_000,
    max_train: int = 200_000,
) -> Tuple[dict, np.ndarray]:
    """
    Split (k+1)-simplices (columns of D_{k+1}) into train/val/test.

    Positive pairs at each split = C(d,2) face pairs of k-simplices from those
    simplices, deduplicated and excluding pairs already seen in training.
    Negative pairs = random k-simplex pairs not upper-adjacent at all.

    Negative sampling protocol (no future leakage):
      train negatives : reject only training positives
                        (val/test positives unknown at train time)
      val/test negatives : reject ALL positives (strict true negatives for eval)

    Val and test positive sets are made disjoint: any pair in val_pos is
    excluded from test_pos to prevent val→test contamination via model selection.

    Returns:
        splits      dict  train/val/test each with 'pos' [N,2] and 'neg' [N,2]
        train_pairs [M,2] full (deduplicated) training coface pairs
                    (passed to structural baselines; may exceed max_train)
    """
    face_matrix, d = _face_matrix(D)
    n_k = int(D.shape[0])
    n_kp1 = int(D.shape[1])
    pair_cols = list(combinations(range(d), 2))

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_kp1)
    n_test = int(n_kp1 * test_frac)
    n_val = int(n_kp1 * val_frac)
    n_train = n_kp1 - n_val - n_test

    idx_train = perm[:n_train]
    idx_val = perm[n_train : n_train + n_val]
    idx_test = perm[n_train + n_val :]

    def pairs_for(idx: np.ndarray) -> np.ndarray:
        if len(idx) == 0:
            return np.empty((0, 2), dtype=np.int64)
        faces = face_matrix[idx]
        parts = [np.sort(faces[:, [a, b]], axis=1) for a, b in pair_cols]
        return np.vstack(parts)

    train_raw = pairs_for(idx_train)
    val_raw = pairs_for(idx_val)
    test_raw = pairs_for(idx_test)

    train_pairs = np.unique(train_raw, axis=0)
    train_hset = set(_pairs_hash(train_pairs, n_k).tolist())

    def dedup_excl(raw: np.ndarray, forbidden: set) -> np.ndarray:
        """Unique pairs from raw not in forbidden."""
        if len(raw) == 0:
            return np.empty((0, 2), dtype=np.int64)
        unique = np.unique(raw, axis=0)
        h = _pairs_hash(unique, n_k)
        mask = np.fromiter(
            (hi not in forbidden for hi in h.tolist()), dtype=bool, count=len(h)
        )
        return unique[mask]



    val_pos = dedup_excl(val_raw, train_hset)
    val_hset = set(_pairs_hash(val_pos, n_k).tolist()) if len(val_pos) else set()
    test_pos = dedup_excl(test_raw, train_hset | val_hset)

    if len(test_pos) > max_test:
        test_pos = test_pos[rng.choice(len(test_pos), max_test, replace=False)]
    if len(val_pos) > max(max_test // 5, 1):
        val_pos = val_pos[rng.choice(len(val_pos), max_test // 5, replace=False)]

    test_hset = set(_pairs_hash(test_pos, n_k).tolist()) if len(test_pos) else set()
    all_pos_hset = train_hset | val_hset | test_hset

    def sample_neg(n: int, forbidden: set) -> np.ndarray:
        negs = []
        while len(negs) < n:
            u = rng.integers(0, n_k, size=n * 4)
            v = rng.integers(0, n_k, size=n * 4)
            for ui, vi in zip(u.tolist(), v.tolist()):
                if ui == vi:
                    continue
                a, b = (ui, vi) if ui < vi else (vi, ui)
                h = a * n_k + b
                if h not in forbidden:
                    negs.append((a, b))
                    if len(negs) == n:
                        break
        return np.array(negs, dtype=np.int64)

    train_pos_sub = train_pairs
    if len(train_pos_sub) > max_train:
        train_pos_sub = train_pos_sub[
            rng.choice(len(train_pos_sub), max_train, replace=False)
        ]

    splits: dict = {
        "train": {
            "pos": train_pos_sub,
            "neg": sample_neg(len(train_pos_sub) * neg_ratio, train_hset),
        },
        "val": {
            "pos": val_pos,
            "neg": sample_neg(len(val_pos) * neg_ratio, all_pos_hset),
        },
        "test": {
            "pos": test_pos,
            "neg": sample_neg(len(test_pos) * neg_ratio, all_pos_hset),
        },
    }
    for name in ("train", "val", "test"):
        log(
            f"  {name}: {len(splits[name]['pos']):>7} pos, {len(splits[name]['neg']):>7} neg"
        )

    return splits, train_pairs


def pairs_from_presplit(
    split_dir: str,
    k: int,
    n_k: int,
    neg_ratio: int,
    seed: int,
    max_test: int = 50_000,
    max_train: int = 200_000,
) -> Tuple[dict, np.ndarray]:
    """
    Load pre-split D matrices from prepare_splits.py and generate pair splits.

    Reads D_k{k+1}_train.npz, D_k{k+1}_val.npz, D_k{k+1}_test.npz from
    split_dir and applies the same pair-generation and negative-sampling
    protocol as split_by_simplex, guaranteeing identical splits across all
    methods (GAE, Node2Vec, SLM, structural baselines).

    n_k: number of k-simplices (rows of D_{k+1}) — must match the full complex
         so that negative sampling addresses the correct index range.
    """

    def _load(suffix):
        path = os.path.join(split_dir, f"D_k{k+1}_{suffix}.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Pre-split file not found: {path}\n"
                f"Run prepare_splits.py --data_dir <data_dir> first."
            )
        return sp.load_npz(path).tocsc()

    D_train = _load("train")
    D_val = _load("val")
    D_test = _load("test")

    def _pairs(D: sp.spmatrix) -> np.ndarray:
        if D.shape[1] == 0:
            return np.empty((0, 2), dtype=np.int64)
        fm, d = _face_matrix(D)
        pc = list(combinations(range(d), 2))
        parts = [np.sort(fm[:, [a, b]], axis=1) for a, b in pc]
        return np.vstack(parts)

    train_raw = _pairs(D_train)
    val_raw = _pairs(D_val)
    test_raw = _pairs(D_test)

    rng = np.random.default_rng(seed)

    train_pairs = (
        np.unique(train_raw, axis=0)
        if len(train_raw)
        else np.empty((0, 2), dtype=np.int64)
    )
    train_hset = set(_pairs_hash(train_pairs, n_k).tolist())

    def dedup_excl(raw: np.ndarray, forbidden: set) -> np.ndarray:
        if len(raw) == 0:
            return np.empty((0, 2), dtype=np.int64)
        unique = np.unique(raw, axis=0)
        h = _pairs_hash(unique, n_k)
        mask = np.fromiter(
            (hi not in forbidden for hi in h.tolist()), dtype=bool, count=len(h)
        )
        return unique[mask]

    val_pos = dedup_excl(val_raw, train_hset)
    val_hset = set(_pairs_hash(val_pos, n_k).tolist()) if len(val_pos) else set()
    test_pos = dedup_excl(test_raw, train_hset | val_hset)

    if len(test_pos) > max_test:
        test_pos = test_pos[rng.choice(len(test_pos), max_test, replace=False)]
    if len(val_pos) > max(max_test // 5, 1):
        val_pos = val_pos[rng.choice(len(val_pos), max_test // 5, replace=False)]

    test_hset = set(_pairs_hash(test_pos, n_k).tolist()) if len(test_pos) else set()
    all_pos_hset = train_hset | val_hset | test_hset

    def sample_neg(n: int, forbidden: set) -> np.ndarray:
        negs = []
        while len(negs) < n:
            u = rng.integers(0, n_k, size=n * 4)
            v = rng.integers(0, n_k, size=n * 4)
            for ui, vi in zip(u.tolist(), v.tolist()):
                if ui == vi:
                    continue
                a, b = (ui, vi) if ui < vi else (vi, ui)
                h = a * n_k + b
                if h not in forbidden:
                    negs.append((a, b))
                    if len(negs) == n:
                        break
        return np.array(negs, dtype=np.int64)

    train_pos_sub = train_pairs
    if len(train_pos_sub) > max_train:
        train_pos_sub = train_pos_sub[
            rng.choice(len(train_pos_sub), max_train, replace=False)
        ]

    splits: dict = {
        "train": {
            "pos": train_pos_sub,
            "neg": sample_neg(len(train_pos_sub) * neg_ratio, train_hset),
        },
        "val": {
            "pos": val_pos,
            "neg": sample_neg(len(val_pos) * neg_ratio, all_pos_hset),
        },
        "test": {
            "pos": test_pos,
            "neg": sample_neg(len(test_pos) * neg_ratio, all_pos_hset),
        },
    }
    for name in ("train", "val", "test"):
        log(
            f"  {name}: {len(splits[name]['pos']):>7} pos, {len(splits[name]['neg']):>7} neg"
        )

    return splits, train_pairs


def hodge_adj_pairs_split(
    D_lo: Optional[sp.spmatrix],
    D_hi: Optional[sp.spmatrix],
    n_k: int,
    val_frac: float,
    test_frac: float,
    neg_ratio: int,
    seed: int,
    max_test: int = 50_000,
    max_train: int = 200_000,
) -> Tuple[dict, np.ndarray]:
    """
    Build train/val/test splits from Hodge k-Laplacian adjacency.

    Positive pairs are off-diagonal nonzeros of L_k = B_k^T B_k + B_{k+1} B_{k+1}^T:
      Lower adjacency (B_k^T B_k):   k-simplices sharing a (k-1)-face
      Upper adjacency (B_{k+1} B_{k+1}^T): k-simplices sharing a (k+1)-coface

    All unique pairs (i<j) where L_k[i,j] != 0 are collected, randomly split
    into train/val/test, and negatives are sampled uniformly from non-adjacent
    pairs.  This replaces the old coface-column extraction so the task is
    same-level simplex adjacency prediction rather than simplex-completion.

    Returns:
        splits      dict  train/val/test each with 'pos' [N,2] and 'neg' [N,2]
        train_pairs [M,2] training positive pairs (for structural baselines)
    """
    rng = np.random.default_rng(seed)

    pos_sets = []

    if D_lo is not None:
        Bk = D_lo.tocsc().astype(np.float32)
        Llo = (Bk.T @ Bk).tocoo()
        mask = Llo.row < Llo.col
        rows = Llo.row[mask].astype(np.int64)
        cols = Llo.col[mask].astype(np.int64)
        if len(rows):
            pos_sets.append(np.column_stack([rows, cols]))

    if D_hi is not None:
        Bkp1 = D_hi.tocsr().astype(np.float32)
        Lup = (Bkp1 @ Bkp1.T).tocoo()
        mask = Lup.row < Lup.col
        rows = Lup.row[mask].astype(np.int64)
        cols = Lup.col[mask].astype(np.int64)
        if len(rows):
            pos_sets.append(np.column_stack([rows, cols]))

    if not pos_sets:
        empty = np.empty((0, 2), dtype=np.int64)
        splits = {s: {"pos": empty, "neg": empty} for s in ("train", "val", "test")}
        return splits, empty

    all_pos = np.unique(np.vstack(pos_sets), axis=0)
    N = len(all_pos)

    perm = rng.permutation(N)
    n_test = max(1, int(N * test_frac))
    n_val = max(1, int(N * val_frac))
    n_train = N - n_val - n_test

    idx_train = perm[:n_train]
    idx_val = perm[n_train : n_train + n_val]
    idx_test = perm[n_train + n_val :]

    train_pairs = all_pos[idx_train]
    val_pos = all_pos[idx_val]
    test_pos = all_pos[idx_test]

    if len(test_pos) > max_test:
        test_pos = test_pos[rng.choice(len(test_pos), max_test, replace=False)]
    if len(val_pos) > max(max_test // 5, 1):
        val_pos = val_pos[rng.choice(len(val_pos), max_test // 5, replace=False)]
    train_pos_sub = train_pairs
    if len(train_pos_sub) > max_train:
        train_pos_sub = train_pos_sub[
            rng.choice(len(train_pos_sub), max_train, replace=False)
        ]

    train_hset = set(_pairs_hash(train_pairs, n_k).tolist())
    val_hset = set(_pairs_hash(val_pos, n_k).tolist()) if len(val_pos) else set()
    test_hset = set(_pairs_hash(test_pos, n_k).tolist()) if len(test_pos) else set()
    all_pos_hset = train_hset | val_hset | test_hset

    def sample_neg(n: int, forbidden: set) -> np.ndarray:
        negs = []
        while len(negs) < n:
            u = rng.integers(0, n_k, size=n * 4)
            v = rng.integers(0, n_k, size=n * 4)
            for ui, vi in zip(u.tolist(), v.tolist()):
                if ui == vi:
                    continue
                a, b = (ui, vi) if ui < vi else (vi, ui)
                h = a * n_k + b
                if h not in forbidden:
                    negs.append((a, b))
                    if len(negs) == n:
                        break
        return np.array(negs, dtype=np.int64)

    splits: dict = {
        "train": {
            "pos": train_pos_sub,
            "neg": sample_neg(len(train_pos_sub) * neg_ratio, train_hset),
        },
        "val": {
            "pos": val_pos,
            "neg": sample_neg(len(val_pos) * neg_ratio, all_pos_hset),
        },
        "test": {
            "pos": test_pos,
            "neg": sample_neg(len(test_pos) * neg_ratio, all_pos_hset),
        },
    }
    for name in ("train", "val", "test"):
        log(
            f"  {name}: {len(splits[name]['pos']):>7} pos, {len(splits[name]['neg']):>7} neg"
        )

    return splits, train_pairs


def coface_baseline_scores(
    train_pairs: np.ndarray,
    n_k: int,
    test_pos: np.ndarray,
    test_neg: np.ndarray,
    k: int,
) -> Dict[str, dict]:
    """
    Common cofaces, Jaccard, Adamic-Adar on the training upper-adjacency graph.

    For k=0 this is identical to classic Common Neighbors / Jaccard / AA on the
    graph.  For k>0 it operates on the upper-adjacency graph at level k.
    """
    label = {0: "node", 1: "edge", 2: "triangle"}.get(k, f"k={k}")
    log(f"  Computing coface baselines (Common / Jaccard / Adamic-Adar) [{label}]…")

    adj = [set() for _ in range(n_k)]
    for u, v in train_pairs:
        adj[u].add(int(v))
        adj[v].add(int(u))
    deg = np.array([len(adj[i]) for i in range(n_k)], dtype=np.float64)

    def score_pairs(pairs):
        cn = np.zeros(len(pairs))
        jc = np.zeros(len(pairs))
        aa = np.zeros(len(pairs))
        for i, (u, v) in enumerate(pairs):
            Nu, Nv = adj[u], adj[v]
            inter = Nu & Nv
            union = Nu | Nv
            cn[i] = len(inter)
            jc[i] = len(inter) / max(len(union), 1)
            aa[i] = sum(1.0 / np.log(max(deg[w], 2)) for w in inter)
        return cn, jc, aa

    all_pairs = np.vstack([test_pos, test_neg])
    labels = np.array([1] * len(test_pos) + [0] * len(test_neg))
    cn, jc, aa = score_pairs(all_pairs.tolist())

    cn_name = "common_cofaces" if k == 0 else "common_neighbors"
    results = {}
    for name, scores in [(cn_name, cn), ("jaccard", jc), ("adamic_adar", aa)]:
        key = f"{name}_k{k}"
        auc = roc_auc_score(labels, scores)
        ap = average_precision_score(labels, scores)
        results[key] = {"auc": auc, "ap": ap}
        log(f"  {key:<25} AUC={auc:.4f}  AP={ap:.4f}")
    return results


def compute_level_features(
    data_dir: str, k: int, D_k1: Optional[sp.spmatrix], D_k2: Optional[sp.spmatrix]
) -> Optional[np.ndarray]:
    """
    Compute feature matrix for k-simplices by aggregating X_k0 node features.

    k=0 : X_k0 directly                                    [n_nodes, F]
    k=1 : mean of X_k0 for the 2 endpoint nodes            [n_edges, F]
    k=2 : mean of X_k0 over the 3 corner nodes             [n_tris,  F]
    Returns None if X_k0.npy is not found.
    """
    feat_path = os.path.join(data_dir, "X_k0.npy")
    if not os.path.exists(feat_path):
        return None
    X = np.load(feat_path).astype(np.float32)

    if k == 0:
        return X

    if k == 1 and D_k1 is not None:
        D1_abs = abs(D_k1).tocsc()
        D1_abs.sort_indices()
        base = D1_abs.indptr[:-1]
        src = D1_abs.indices[base]
        dst = D1_abs.indices[base + 1]
        return (X[src] + X[dst]) * 0.5

    if k == 2 and D_k1 is not None and D_k2 is not None:

        D1_abs = abs(D_k1).tocsc()
        D1_abs.sort_indices()
        b1 = D1_abs.indptr[:-1]
        src = D1_abs.indices[b1]
        dst = D1_abs.indices[b1 + 1]
        edge_feat = (X[src] + X[dst]) * 0.5

        D2_abs = abs(D_k2).tocsc()
        D2_abs.sort_indices()
        b2 = D2_abs.indptr[:-1]
        e0 = D2_abs.indices[b2]
        e1 = D2_abs.indices[b2 + 1]
        e2 = D2_abs.indices[b2 + 2]
        return (edge_feat[e0] + edge_feat[e1] + edge_feat[e2]) / 3.0

    return None


def feature_cosine_auc(
    X: np.ndarray, test_pos: np.ndarray, test_neg: np.ndarray
) -> Tuple[float, float]:
    norms = np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-9)
    Xn = X / norms
    pairs = np.vstack([test_pos, test_neg])
    labels = np.array([1] * len(test_pos) + [0] * len(test_neg))
    scores = (Xn[pairs[:, 0]] * Xn[pairs[:, 1]]).sum(axis=1)
    return roc_auc_score(labels, scores), average_precision_score(labels, scores)


class _GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, X: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        return torch.spmm(adj_norm, self.W(X))


class GAEModel(nn.Module):
    """2-layer GCN encoder with dot-product decoder."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.enc1 = _GCNLayer(in_dim, hidden)
        self.enc2 = _GCNLayer(hidden, out_dim)

    def encode(self, X: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        return self.enc2(F.relu(self.enc1(X, adj_norm)), adj_norm)

    def decode(self, z: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
        return (z[pairs[:, 0]] * z[pairs[:, 1]]).sum(dim=1)


def _build_norm_adj(
    train_pairs: np.ndarray, n: int, device: torch.device
) -> torch.Tensor:
    """Symmetric normalised adjacency D^{-1/2}(A+I)D^{-1/2} as sparse tensor."""
    row = np.concatenate([train_pairs[:, 0], train_pairs[:, 1], np.arange(n)])
    col = np.concatenate([train_pairs[:, 1], train_pairs[:, 0], np.arange(n)])
    data = np.ones(len(row), dtype=np.float32)
    A_sp = sp.coo_matrix((data, (row, col)), shape=(n, n))
    deg = np.array(A_sp.sum(axis=1)).squeeze().clip(min=1)
    d_iv = 1.0 / np.sqrt(deg)
    data_norm = data * d_iv[row] * d_iv[col]
    A_norm = sp.coo_matrix((data_norm, (row, col)), shape=(n, n))
    return (
        torch.sparse_coo_tensor(
            torch.tensor(np.stack([A_norm.row, A_norm.col]), dtype=torch.long),
            torch.tensor(A_norm.data, dtype=torch.float32),
            (n, n),
        )
        .coalesce()
        .to(device)
    )


def train_level_gae(
    X_feat: Optional[np.ndarray],
    train_pairs: np.ndarray,
    n_simplices: int,
    val_pos: np.ndarray,
    val_neg: np.ndarray,
    test_pos: np.ndarray,
    test_neg: np.ndarray,
    device: torch.device,
    hidden: int = 256,
    out_dim: int = 64,
    epochs: int = 300,
    lr: float = 0.01,
    seed: int = 0,
) -> torch.Tensor:
    """
    Train a GAE on the upper-adjacency graph at any level.
    X_feat: feature matrix [n_simplices, F], or None → random init (pure structure).
    """
    if X_feat is None:
        init_dim = min(n_simplices, 64)
        X_feat = (
            np.random.default_rng(seed)
            .standard_normal((n_simplices, init_dim))
            .astype(np.float32)
            * 0.1
        )
    log(
        f"  Training GAE ({epochs} ep, hidden={hidden}, out={out_dim}, "
        f"X={X_feat.shape}, n={n_simplices})…"
    )

    X = torch.tensor(X_feat, dtype=torch.float32).to(device)
    adj_norm = _build_norm_adj(train_pairs, n_simplices, device)
    model = GAEModel(X.shape[1], hidden, out_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    rng = np.random.default_rng(seed)
    tr_pos_set = set(map(tuple, train_pairs.tolist()))
    tr_neg = []
    while len(tr_neg) < len(train_pairs):
        u, v = int(rng.integers(0, n_simplices)), int(rng.integers(0, n_simplices))
        if u != v and (u, v) not in tr_pos_set and (v, u) not in tr_pos_set:
            tr_neg.append((u, v))
    tr_pos_t = torch.tensor(train_pairs, dtype=torch.long).to(device)
    tr_neg_t = torch.tensor(tr_neg, dtype=torch.long).to(device)
    tr_pairs = torch.cat([tr_pos_t, tr_neg_t])
    tr_lbls = torch.cat([torch.ones(len(tr_pos_t)), torch.zeros(len(tr_neg_t))]).to(
        device
    )

    val_np = np.vstack([val_pos, val_neg])
    val_lbls = np.array([1] * len(val_pos) + [0] * len(val_neg))

    best_val, best_emb = 0.0, None
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        z = model.encode(X, adj_norm)
        loss = F.binary_cross_entropy_with_logits(model.decode(z, tr_pairs), tr_lbls)
        loss.backward()
        opt.step()

        if (ep + 1) % 50 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                z = model.encode(X, adj_norm)
                vp_t = torch.tensor(val_np, dtype=torch.long).to(device)
                vs = torch.sigmoid(model.decode(z, vp_t)).cpu().numpy()
            vauc = roc_auc_score(val_lbls, vs)
            log(f"    ep {ep+1}/{epochs}  loss={float(loss):.4f}  val_auc={vauc:.4f}")
            if vauc > best_val:
                best_val = vauc
                best_emb = z.detach().clone()

    if best_emb is None:
        model.eval()
        with torch.no_grad():
            best_emb = model.encode(X, adj_norm).detach()
    return best_emb


def dot_product_auc(
    emb: torch.Tensor, test_pos: np.ndarray, test_neg: np.ndarray
) -> Tuple[float, float]:
    emb_n = F.normalize(emb.float(), dim=1).cpu().numpy()
    pairs = np.vstack([test_pos, test_neg])
    labels = np.array([1] * len(test_pos) + [0] * len(test_neg))
    scores = (emb_n[pairs[:, 0]] * emb_n[pairs[:, 1]]).sum(axis=1)
    return roc_auc_score(labels, scores), average_precision_score(labels, scores)


def evaluate_embeddings(
    name: str,
    emb: torch.Tensor,
    splits: dict,
    args,
    device: torch.device,
    results: dict,
) -> None:
    test_pos = splits["test"]["pos"]
    test_neg = splits["test"]["neg"]
    auc, ap = dot_product_auc(emb, test_pos, test_neg)
    results[f"{name}/dot"] = {"auc": auc, "ap": ap}
    log(f"  [{name}] dot   AUC={auc:.4f}  AP={ap:.4f}")


@torch.no_grad()
def extract_level_walk_embeddings(
    model,
    batcher,
    k: int,
    n_k: int,
    offset: int,
    n_batches: int,
    device,
    min_coverage: float = 0.0,
    max_batches: Optional[int] = None,
    fallback_emb: Optional[torch.Tensor] = None,
    coverage_label: str = "",
) -> torch.Tensor:
    """
    Pool walk hidden states at level k into per-simplex embeddings.
    offset = offs_all[k]  (global-id start for level k).
    """
    label = {0: "node", 1: "edge", 2: "triangle"}.get(k, f"k={k}")

    H = model.bridge.tok.weight.shape[-1]
    acc = torch.zeros(n_k, H, device="cpu")
    cnt = torch.zeros(n_k, device="cpu", dtype=torch.long)
    model.eval()
    min_batches = int(n_batches)
    batch_cap = int(max_batches) if max_batches is not None else min_batches
    batch_cap = max(min_batches, batch_cap)
    min_coverage = float(np.clip(min_coverage, 0.0, 1.0))
    cov_suffix = ""
    if min_coverage > 0.0 and batch_cap > min_batches:
        cov_suffix = f", target_cov={min_coverage:.2f}, cap={batch_cap}"
    log(
        f"  Extracting k={k} ({label}) walk embeddings ({min_batches} batches{cov_suffix})…"
    )

    i = 0
    while i < batch_cap:
        covered = int((cnt > 0).sum())
        if i >= min_batches and min_coverage > 0.0:
            if n_k == 0 or covered / max(n_k, 1) >= min_coverage:
                break
        if (i + 1) % 50 == 0:
            log(f"    batch {i+1}/{batch_cap}  covered={covered}/{n_k}")
        i += 1
        batch = batcher.next_batch()
        ids = batch.input_ids
        levels = batch.levels
        orients = getattr(batch, "orients", None)

        ids_d = ids.to(device)
        lvl_d = levels.to(device)
        ori_d = orients.to(device) if orients is not None else None

        z = model.bridge.forward_inputs(ids_d, levels=lvl_d, orients=ori_d)
        h_seq = model.decoder(z)

        h_raw = h_seq.detach().float().cpu()
        h_cpu = h_raw

        km = (levels == k).cpu()
        pos = km.nonzero(as_tuple=False)
        if pos.numel() == 0:
            continue
        b_idx = pos[:, 0]
        t_idx = pos[:, 1]
        raw_ids = ids.cpu()[b_idx, t_idx]
        simp_ids = raw_ids - offset
        h_vals = h_cpu[b_idx, t_idx, :]
        valid = (simp_ids >= 0) & (simp_ids < n_k)
        simp_ids = simp_ids[valid]
        h_vals = h_vals[valid]
        acc.index_add_(0, simp_ids, h_vals)
        cnt.index_add_(0, simp_ids, torch.ones(simp_ids.numel(), dtype=torch.long))

    missing = cnt == 0
    n_zero = int(missing.sum())
    if n_zero:
        msg_label = f" [{coverage_label}]" if coverage_label else ""
        log(f"  [warn]{msg_label} {n_zero}/{n_k} simplices never visited")

    emb = acc / cnt.clamp(min=1).float().unsqueeze(1)
    if n_zero and fallback_emb is not None:
        fb = fallback_emb.detach().float().cpu()
        if fb.shape == emb.shape:
            emb[missing] = fb[missing]
            log(
                f"  [fallback] filled {n_zero}/{n_k} missing k={k} embeddings from tok.weight"
            )
        else:
            log(
                f"  [fallback] skipped: fallback shape {tuple(fb.shape)} "
                f"!= walk shape {tuple(emb.shape)}"
            )
    elif n_zero:
        log(f"  [warn] {n_zero}/{n_k} embeddings remain zero")
    return emb.to(device)


def _parse_walk_levels(s) -> Optional[List[int]]:
    if s is None:
        return None
    if isinstance(s, (list, tuple)):
        vals = [int(x) for x in s]
        return vals or None
    s = str(s).strip()
    if not s:
        return None
    vals = [int(x.strip()) for x in s.split(",") if x.strip()]
    return vals or None


def _parse_level_prob_floor(s) -> Optional[Dict[int, float]]:
    if s is None:
        return None
    if isinstance(s, dict):
        return {int(k): float(v) for k, v in s.items()}
    s = str(s).strip()
    if not s:
        return None
    d = json.loads(s)
    return {int(k): float(v) for k, v in d.items()}


def _make_batcher(
    args, data_dir, n_k_all, offs_all, MASK_ID, device, level_prob_floor=None
):
    from src.slm_randomwalk import MultiKRandomWalkBatcher
    from src.slm_utils import load_D_list

    kmax = int(getattr(args, "kmax", 2))
    use_top_cofaces = bool(int(getattr(args, "use_top_cofaces", 0)))
    full_D_list = load_D_list(data_dir, kmax=kmax + int(use_top_cofaces))
    D_list = full_D_list[:kmax]
    D_top_extra = full_D_list[kmax] if use_top_cofaces and len(full_D_list) > kmax else None
    walk_k_choices = _parse_walk_levels(getattr(args, "walk_levels", ""))
    if level_prob_floor is None:
        level_prob_floor = _parse_level_prob_floor(
            getattr(args, "level_prob_floor", "")
        )
    k0_no_stay = getattr(args, "k0_no_stay", 0)
    eval_k0_no_stay = getattr(args, "eval_k0_no_stay", None)
    if eval_k0_no_stay is not None:
        k0_no_stay = eval_k0_no_stay
    return MultiKRandomWalkBatcher(
        D_list=D_list,
        walk_type=getattr(args, "walk_type", "hodge_signed"),
        D_top_extra=D_top_extra,
        n_k=n_k_all,
        offs=offs_all[:-1],
        seq_len=int(getattr(args, "seq_len", 240)),
        batch_tokens=int(getattr(args, "batch_tokens", 7000)),
        k_choices=walk_k_choices,
        device=device,
        seed=int(getattr(args, "seed", 42)),
        reset_id=MASK_ID,
        restart_prob=float(getattr(args, "restart_prob", 0.15)),
        forbid_immediate_backtrack=bool(
            int(getattr(args, "forbid_immediate_backtrack", 0))
        ),
        enable_k2_extension=bool(int(getattr(args, "enable_k2_extension", 1))),
        root_sampling="stratified_level",
        max_stay_frac=float(getattr(args, "max_stay_frac", 0.5)),
        k0_no_stay=bool(int(k0_no_stay)),
        level_prob_floor=level_prob_floor,
    )


def build_level_batcher(args, data_dir, n_k_all, offs_all, MASK_ID, device, level: int):
    """Batcher restricted to level-k roots (level_prob_floor={level: 1.0})."""
    return _make_batcher(
        args,
        data_dir,
        n_k_all,
        offs_all,
        MASK_ID,
        device,
        level_prob_floor={level: 1.0},
    )


def build_full_batcher(args, data_dir, n_k_all, offs_all, MASK_ID, device):
    """Batcher with default multi-level sampling (for k=1 AR evaluation)."""
    return _make_batcher(
        args, data_dir, n_k_all, offs_all, MASK_ID, device, level_prob_floor=None
    )


def run_node2vec(
    edges: np.ndarray,
    n_nodes: int,
    device,
    dim=128,
    walk_length=40,
    walks_per_node=10,
    context=20,
    epochs=5,
) -> Optional[torch.Tensor]:
    try:
        from torch_geometric.nn import Node2Vec
    except ImportError:
        log("  torch_geometric not available — skipping Node2Vec")
        return None
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    edge_index = torch.tensor(np.stack([src, dst]), dtype=torch.long).to(device)
    n2v = Node2Vec(
        edge_index,
        embedding_dim=dim,
        walk_length=walk_length,
        context_size=context,
        walks_per_node=walks_per_node,
        p=1.0,
        q=1.0,
        num_nodes=n_nodes,
        sparse=True,
    ).to(device)
    loader = n2v.loader(batch_size=512, shuffle=True, num_workers=0)
    opt = torch.optim.SparseAdam(list(n2v.parameters()), lr=0.01)
    log(f"  Training Node2Vec ({epochs} epochs, n={n_nodes}, edges={len(edges)})…")
    for ep in range(epochs):
        n2v.train()
        total = 0.0
        for pos_rw, neg_rw in loader:
            opt.zero_grad()
            loss = n2v.loss(pos_rw.to(device), neg_rw.to(device))
            loss.backward()
            opt.step()
            total += float(loss)
        log(f"    epoch {ep+1}/{epochs}  loss={total:.3f}")
    n2v.eval()
    with torch.no_grad():
        return n2v.embedding.weight.detach()




@torch.no_grad()
def evaluate_edge_next_step_prediction(
    model,
    batcher,
    n_edges,
    edge_offset,
    n_batches,
    device,
    ctx_len=4,
    n_neg=50,
    max_pairs=20000,
    L_k=None,
):
    """
    Evaluate k=1 next-edge AR prediction aligned with the training objective.

    Multi-positive evaluation: for each context edge e (last token in prefix),
    the Laplacian support N(e) = {j : L_k[j,e] != 0} are ALL valid next steps
    (they are sampled with probability proportional to |L_k[j,e]|). Negatives
    are sampled strictly outside N(e). This avoids penalising the model for
    correctly scoring other valid transitions highly.

    If L_k is None, falls back to single-positive (old behaviour).
    """
    model.eval()
    run_len = ctx_len + 1
    ctx_gids_list, ctx_lvls_list, ctx_ors_list, tgt_gids_list = [], [], [], []

    if L_k is not None:
        L_k_csc = L_k.tocsc()
    else:
        L_k_csc = None

    log(f"  Collecting k=1 walk sequences ({n_batches} batches, ctx={ctx_len})…")
    for _ in range(n_batches):
        batch = batcher.next_batch()
        ids_cpu = batch.input_ids.cpu()
        lvl_cpu = batch.levels.cpu()
        ors_cpu = getattr(batch, "orients", None)
        if ors_cpu is not None:
            ors_cpu = ors_cpu.cpu()
        B, T = ids_cpu.shape
        for b in range(B):
            lv = lvl_cpu[b]
            gi = ids_cpu[b]
            ori = ors_cpu[b] if ors_cpu is not None else None
            t = 0
            while t <= T - run_len:
                if bool((lv[t : t + run_len] == 1).all()):
                    g_seg = gi[t : t + run_len].tolist()
                    l_seg = lv[t : t + run_len].tolist()
                    o_seg = (
                        ori[t : t + run_len].tolist()
                        if ori is not None
                        else [1] * run_len
                    )
                    tgt_local = g_seg[-1] - edge_offset
                    if 0 <= tgt_local < n_edges:
                        ctx_gids_list.append(g_seg[:-1])
                        ctx_lvls_list.append(l_seg[:-1])
                        ctx_ors_list.append(o_seg[:-1])
                        tgt_gids_list.append(g_seg[-1])
                t += 1
        if len(tgt_gids_list) >= max_pairs:
            break

    N = len(tgt_gids_list)
    if N < 100:
        log(f"  [edge_seq] only {N} pairs — too few, skipping")
        return {}
    if N > max_pairs:
        rng_sub = np.random.default_rng(42)
        idx = rng_sub.choice(N, max_pairs, replace=False)
        ctx_gids_list = [ctx_gids_list[i] for i in idx]
        ctx_lvls_list = [ctx_lvls_list[i] for i in idx]
        ctx_ors_list = [ctx_ors_list[i] for i in idx]
        tgt_gids_list = [tgt_gids_list[i] for i in idx]
        N = max_pairs

    ctx_gids_arr = np.array(ctx_gids_list, dtype=np.int64)
    ctx_lvls_arr = np.array(ctx_lvls_list, dtype=np.int64)
    ctx_ors_arr = np.array(ctx_ors_list, dtype=np.int64)
    tgt_gids_arr = np.array(tgt_gids_list, dtype=np.int64)



    ctx_last_gids = ctx_gids_arr[:, -1]
    ctx_last_local = ctx_last_gids - edge_offset


    if L_k_csc is not None:
        support_sets = []
        for e_loc in ctx_last_local:
            col = L_k_csc.getcol(int(e_loc))
            nbrs = col.indices.copy()
            support_sets.append(set(nbrs.tolist()))
    else:
        support_sets = None

    log(
        f"  [edge_seq] scoring {N} steps (n_neg={n_neg}, multi-pos={L_k_csc is not None})…"
    )
    batch_size = 32
    E = model.out.weight.detach().float()



    rng_s = np.random.default_rng(0)
    all_edge_locals = np.arange(n_edges, dtype=np.int64)

    auc_list, mrr_list, h1_list, h10_list = [], [], [], []

    for i in range(0, N, batch_size):
        sl = slice(i, min(i + batch_size, N))
        Bi = sl.stop - sl.start
        inp = torch.tensor(ctx_gids_arr[sl], dtype=torch.long, device=device)
        lvl = torch.tensor(ctx_lvls_arr[sl], dtype=torch.long, device=device)
        ori = torch.tensor(ctx_ors_arr[sl], dtype=torch.long, device=device)
        tgt = torch.tensor(tgt_gids_arr[sl], dtype=torch.long, device=device)

        h_last = model(inp, lvl, orients=ori)[:, -1, :].float()

        scores_all = (
            (h_last @ E[edge_offset : edge_offset + n_edges].to(device).T).cpu().numpy()
        )


        tgt_local_batch = tgt_gids_arr[sl] - edge_offset

        for b in range(Bi):
            s_all = scores_all[b]
            t_loc = int(tgt_local_batch[b])
            pos_score = float(s_all[t_loc])

            if support_sets is not None:
                support = support_sets[i + b]

                neg_pool = np.array(
                    [e for e in range(n_edges) if e not in support], dtype=np.int64
                )
                if len(neg_pool) < n_neg:
                    neg_pool = all_edge_locals
            else:
                neg_pool = all_edge_locals

            neg_idx = rng_s.choice(neg_pool, size=n_neg, replace=False)
            neg_scores = s_all[neg_idx]

            better = int((neg_scores > pos_score).sum())
            n_total = n_neg
            auc_list.append(1.0 - better / n_total)
            rank = better + 1
            mrr_list.append(1.0 / rank)
            h1_list.append(float(rank == 1))
            h10_list.append(float(rank <= 10))

    auc = float(np.mean(auc_list))
    mrr = float(np.mean(mrr_list))
    h1 = float(np.mean(h1_list))
    h10 = float(np.mean(h10_list))

    rand_mrr = sum(1.0 / r for r in range(1, n_neg + 2)) / (n_neg + 1)
    rand_h1 = 1.0 / (n_neg + 1)
    rand_h10 = min(10, n_neg + 1) / (n_neg + 1)
    log(
        f"  [edge_seq/ar] AUC={auc:.4f}  MRR={mrr:.4f}  Hit@1={h1:.4f}  Hit@10={h10:.4f}"
        f"  (rand MRR≈{rand_mrr:.3f} H@1≈{rand_h1:.3f} H@10≈{rand_h10:.3f}, multi-pos)"
    )

    return {
        "edge_seq/ar": {"auc": auc, "ap": mrr, "mrr": mrr, "hit1": h1, "hit10": h10}
    }


def load_slm_model(
    ckpt_path: str,
    data_dir: str,
    device: torch.device,
    model_data_dir: Optional[str] = None,
):
    from src.slm_architect import GraphLMPretrainer
    from src.slm_utils import load_D_list
    from src.slm_args import build_parser

    log(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})

    parser = build_parser()
    args = parser.parse_args([])
    for k, v in ckpt_args.items():
        if hasattr(args, k):
            setattr(args, k, v)
    args.data_dir = data_dir


    _model_dir = model_data_dir if model_data_dir is not None else data_dir
    D_list = load_D_list(_model_dir, kmax=int(getattr(args, "kmax", 2)))
    n_k_all = [D_list[0].shape[0] if D_list else 0]
    for d in D_list:
        n_k_all.append(d.shape[1] if d is not None else 0)
    offs_all = [0]
    for nk in n_k_all:
        offs_all.append(offs_all[-1] + int(nk))
    Ntot = offs_all[-1]
    MASK_ID = Ntot
    k_bounds = [(offs_all[i], offs_all[i] + n_k_all[i]) for i in range(len(n_k_all))]

    model = GraphLMPretrainer(
        args, vocab_size=Ntot + 1, k_bounds=k_bounds, D_list=D_list
    ).to(device)
    msd = ckpt.get("model", ckpt)
    fixed = {
        (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v
        for k, v in msd.items()
    }


    model_sd = model.state_dict()
    filtered = {
        k: v
        for k, v in fixed.items()
        if k not in model_sd or v.shape == model_sd[k].shape
    }
    skipped = [
        k for k in fixed if k in model_sd and fixed[k].shape != model_sd[k].shape
    ]
    if skipped:
        log(f"[load] shape-mismatch keys skipped (will use model init): {skipped}")
    model.load_state_dict(filtered, strict=False)
    model.eval()
    log(f"Levels: {n_k_all}  vocab: {Ntot+1}")

    return model, args, n_k_all, offs_all, MASK_ID


LEVEL_LABEL = {
    0: "node→edge (link pred)",
    1: "edge→adj edge (Hodge adj)",
    2: "triangle→adj triangle (Hodge adj)",
}


def _build_base_embeddings(
    base_seed: int, args, device, _slm_models, D_ops, _tc_dir_override
) -> Dict[int, Dict[str, torch.Tensor]]:
    """
    Train baseline embeddings (GAE, Node2Vec, Simplex2Vec) and extract SLM
    embeddings once using base_seed.  Returns base_embs[k][name] = CPU tensor.
    Only negative sampling varies per seed; call this once
    before the seed loop and pass base_embs into _eval_one_seed.
    """
    log(f"\n{'#'*65}")
    log(f"### Pre-computing base embeddings (base_seed={base_seed})")
    log(f"{'#'*65}")
    torch.manual_seed(base_seed)
    np.random.seed(base_seed)
    setattr(args, "_base_embedding_seed", int(base_seed))
    _orig_seed = args.seed
    args.seed = base_seed

    D_k1 = D_ops[0]
    D_k2 = D_ops[1]
    offs_all = _slm_models[0][3] if _slm_models else None

    base_embs: Dict[int, Dict[str, torch.Tensor]] = {}

    for k in args.levels:
        D = D_ops.get(k)
        if D is None:
            continue

        n_k = int(D.shape[0])
        n_kp1 = int(D.shape[1])

        log(f"\n{'='*65}")
        log(f"=== Pre-computing embeddings k={k} (base_seed={base_seed}) ===")
        log(f"    {n_k} k-simplices,  {n_kp1} (k+1)-simplices")

        if k == 0:
            if args.split_dir:
                _split_train_file = os.path.join(args.split_dir, f"D_k{k+1}_train.npz")
                if not os.path.exists(_split_train_file):
                    log(f"[skip] {_split_train_file} not found")
                    continue
                splits, train_pairs = pairs_from_presplit(
                    args.split_dir,
                    k,
                    n_k,
                    neg_ratio=args.neg_ratio,
                    seed=base_seed,
                    max_test=args.max_test_pairs,
                    max_train=args.max_train_pairs,
                )
            else:
                splits, train_pairs = split_by_simplex(
                    D,
                    val_frac=args.val_frac,
                    test_frac=args.test_frac,
                    neg_ratio=args.neg_ratio,
                    seed=base_seed,
                    max_test=args.max_test_pairs,
                    max_train=args.max_train_pairs,
                )
        else:
            _presplit_file = (
                os.path.join(args.split_dir, f"D_k{k+1}_train.npz")
                if args.split_dir
                else None
            )
            if _presplit_file and os.path.exists(_presplit_file):
                splits, train_pairs = pairs_from_presplit(
                    args.split_dir,
                    k,
                    n_k,
                    neg_ratio=args.neg_ratio,
                    seed=base_seed,
                    max_test=args.max_test_pairs,
                    max_train=args.max_train_pairs,
                )
            else:
                log(f"[skip] k={k}: D_k{k+1}_train.npz not found — skipping")
                continue

        if len(splits["test"]["pos"]) == 0 or len(splits["test"]["neg"]) == 0:
            continue

        X_k = compute_level_features(args.data_dir, k, D_k1, D_k2)
        embs_k: Dict[str, torch.Tensor] = {}

        if not args.skip_gae:
            _gae_feat_dim = (
                X_k.shape[1] if (X_k is not None and not args.no_feat) else 64
            )
            _gae_feat_gb = n_k * _gae_feat_dim * 4 / 1e9
            if n_k > args.gae_max_n:
                log(f"\n[skip] GAE k={k}: n_k={n_k} > gae_max_n={args.gae_max_n}")
            elif _gae_feat_gb > 1.5:
                log(
                    f"\n[skip] GAE k={k}: feature matrix {n_k}×{_gae_feat_dim} "
                    f"≈{_gae_feat_gb:.1f} GB — too large for GPU"
                )
            else:
                log(f"\n=== GAE k={k} ===")
                gae_emb = train_level_gae(
                    None if args.no_feat else X_k,
                    train_pairs,
                    n_k,
                    splits["val"]["pos"],
                    splits["val"]["neg"],
                    splits["test"]["pos"],
                    splits["test"]["neg"],
                    device,
                    hidden=args.gae_hidden,
                    out_dim=args.gae_out_dim,
                    epochs=args.gae_epochs,
                    lr=args.gae_lr,
                    seed=base_seed,
                )
                embs_k[f"gae_k{k}"] = gae_emb.cpu()

        if not args.skip_node2vec:
            if n_k > args.n2v_max_n:
                log(f"\n[skip] Node2Vec k={k}: n_k={n_k} > n2v_max_n={args.n2v_max_n}")
            else:
                log(f"\n=== Node2Vec k={k} ===")
                emb_n2v = run_node2vec(train_pairs, n_k, device, epochs=args.n2v_epochs)
                if emb_n2v is not None:
                    embs_k[f"node2vec_k{k}"] = emb_n2v.cpu()

        if not args.skip_s2v:
            if n_k > args.s2v_max_n:
                log(
                    f"\n[skip] Simplex2Vec k={k}: n_k={n_k} > s2v_max_n={args.s2v_max_n} "
                    f"(CPU Word2Vec too slow)"
                )
            else:
                log(f"\n=== Simplex2Vec k={k} ===")
                try:
                    from eval.simplex2vec_eval import (
                        build_hodge_laplacian,
                        build_transition_table,
                        run_walks as _s2v_run_walks,
                        train_word2vec as _s2v_train_w2v,
                        extract_embeddings as _s2v_extract_emb,
                    )

                    _s2v_dir = (
                        args.train_complex_dir
                        or (
                            os.path.join(args.split_dir, f"train_complex_k{k}")
                            if args.split_dir
                            else None
                        )
                        or args.data_dir
                    )
                    _Lk = build_hodge_laplacian(_s2v_dir, k)
                    if _Lk is not None:
                        _nw = int(_Lk.shape[0])
                        _iptr, _idxs, _cw = build_transition_table(_Lk)
                        _s2v_rng = np.random.default_rng(base_seed)
                        _corpus = _s2v_run_walks(
                            _iptr,
                            _idxs,
                            _cw,
                            _nw,
                            args.s2v_seq_len,
                            args.s2v_walks_per_simplex,
                            0.15,
                            _s2v_rng,
                        )
                        if (
                            args.s2v_max_corpus > 0
                            and len(_corpus) > args.s2v_max_corpus
                        ):
                            _rng_cap = np.random.default_rng(base_seed)
                            _idx_cap = _rng_cap.choice(
                                len(_corpus), args.s2v_max_corpus, replace=False
                            )
                            _corpus = [_corpus[i] for i in sorted(_idx_cap)]
                            log(f"  [s2v] corpus capped to {len(_corpus)} seqs")
                        _w2v = _s2v_train_w2v(
                            _corpus,
                            vector_size=256,
                            window=10,
                            negative=10,
                            epochs=args.s2v_w2v_epochs,
                            workers=1,
                            seed=base_seed,
                        )
                        _emb_s2v = _s2v_extract_emb(_w2v, _nw, 256)
                        embs_k[f"simplex2vec_k{k}"] = _emb_s2v.cpu()
                except Exception as _e:
                    raise RuntimeError(f"Simplex2Vec failed for level {k}") from _e

        if not args.skip_walk:
            _walk_dir = (
                args.train_complex_dir
                or (
                    os.path.join(args.split_dir, f"train_complex_k{k}")
                    if args.split_dir
                    else None
                )
                or args.data_dir
            )
            if args.split_dir is None and os.path.abspath(_walk_dir) == os.path.abspath(
                args.data_dir
            ):
                log(
                    f"[leak-warning] SLM walk extraction for k={k} is using the FULL "
                    f"complex ({_walk_dir}). For held-out link prediction, use "
                    f"--split_dir and train_complex_k{k} so eval walks cannot traverse "
                    f"held-out (k+1)-simplices."
                )
            elif args.split_dir and os.path.abspath(_walk_dir) == os.path.abspath(
                args.data_dir
            ):
                log(
                    f"[leak-warning] --split_dir is set, but SLM walk extraction for "
                    f"k={k} still resolved to full data_dir ({_walk_dir}). Check "
                    f"--train_complex_dir / split/train_complex_k{k}."
                )
            for (
                _mdl,
                _margs,
                _mnk,
                _moffs,
                _mmask,
                _mlabel,
            ) in _slm_models:
                _tok_fallback = None
                log(f"\n=== {_mlabel} tok.weight k={k} (static embedding) ===")
                _vocab_sz = _mdl.bridge.tok.weight.shape[0]
                _H_dim = _mdl.bridge.tok.weight.shape[1]
                _lo_tok = int(_moffs[k])
                _hi_tok = min(_lo_tok + n_k, _vocab_sz)
                if _hi_tok <= _lo_tok:
                    log(
                        f"  [skip] {_mlabel} tokemb k={k}: vocab doesn't cover level "
                        f"(offs={_lo_tok}, vocab={_vocab_sz})"
                    )
                else:
                    _raw_emb = torch.zeros(n_k, _H_dim)
                    _raw_emb[: _hi_tok - _lo_tok] = (
                        _mdl.bridge.tok.weight[_lo_tok:_hi_tok].detach().float().cpu()
                    )
                    if _hi_tok - _lo_tok < n_k:
                        log(
                            f"  [warn] {_mlabel} tokemb k={k}: vocab covers "
                            f"{_hi_tok-_lo_tok}/{n_k} simplices — rest zero"
                        )
                    embs_k[f"{_mlabel}_tokemb_k{k}"] = _raw_emb
                    _tok_fallback = _raw_emb

                log(f"\n=== {_mlabel} walk k={k} (level_prob_floor={{{k}:1.0}}) ===")
                _batcher = build_level_batcher(
                    _margs, _walk_dir, _mnk, _moffs, _mmask, device, level=k
                )
                _emb_walk = extract_level_walk_embeddings(
                    _mdl,
                    _batcher,
                    k,
                    n_k,
                    int(_moffs[k]),
                    args.n_walk_batches,
                    device,
                )
                embs_k[f"{_mlabel}_walk_k{k}"] = _emb_walk.cpu()

                if not args.skip_mixedwalk:
                    log(
                        f"\n=== {_mlabel} mixedwalk k={k} (training-like level mix) ==="
                    )
                    _mixed_batcher = build_full_batcher(
                        _margs, _walk_dir, _mnk, _moffs, _mmask, device
                    )
                    _mixed_max_batches = int(args.n_walk_batches) * max(
                        1, int(args.mixed_walk_max_mult)
                    )
                    _emb_mixed = extract_level_walk_embeddings(
                        _mdl,
                        _mixed_batcher,
                        k,
                        n_k,
                        int(_moffs[k]),
                        args.n_walk_batches,
                        device,
                        min_coverage=float(args.mixed_walk_coverage),
                        max_batches=_mixed_max_batches,
                        fallback_emb=_tok_fallback,
                        coverage_label=f"{_mlabel}_mixedwalk_k{k}",
                    )
                    embs_k[f"{_mlabel}_mixedwalk_k{k}"] = _emb_mixed.cpu()

        base_embs[k] = embs_k
        log(f"  [pre-compute k={k}] embeddings ready: {list(embs_k.keys())}")

    args.seed = _orig_seed
    return base_embs


def _eval_one_seed(
    seed: int,
    args,
    device,
    _slm_models,
    D_ops,
    _tc_dir_override,
    base_embs: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
) -> dict:
    """Run evaluation for one random seed using precomputed embeddings."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    _orig_seed = args.seed
    args.seed = seed

    D_k1 = D_ops[0]
    D_k2 = D_ops[1]
    offs_all = _slm_models[0][3] if _slm_models else None

    results: Dict[str, dict] = {}
    for k in args.levels:
        D = D_ops.get(k)
        if D is None:
            log(f"\n[skip] D_k{k+1}.npz not found — skipping level k={k}")
            continue

        n_k = int(D.shape[0])
        n_kp1 = int(D.shape[1])
        offset_k = offs_all[k] if offs_all is not None else 0

        log(f"\n{'='*65}")
        log(f"=== Level k={k} — {LEVEL_LABEL.get(k, '')} (seed={seed}) ===")
        log(f"    {n_k} k-simplices,  {n_kp1} (k+1)-simplices")

        if k == 0:
            log("Splitting by simplex (node link pred)…")
            if args.split_dir:
                _split_train_file = os.path.join(args.split_dir, f"D_k{k+1}_train.npz")
                if not os.path.exists(_split_train_file):
                    log(
                        f"[skip] {_split_train_file} not found — dataset not split at k={k}"
                    )
                    continue
                splits, train_pairs = pairs_from_presplit(
                    args.split_dir,
                    k,
                    n_k,
                    neg_ratio=args.neg_ratio,
                    seed=seed,
                    max_test=args.max_test_pairs,
                    max_train=args.max_train_pairs,
                )
            else:
                splits, train_pairs = split_by_simplex(
                    D,
                    val_frac=args.val_frac,
                    test_frac=args.test_frac,
                    neg_ratio=args.neg_ratio,
                    seed=seed,
                    max_test=args.max_test_pairs,
                    max_train=args.max_train_pairs,
                )
        else:
            _presplit_file = (
                os.path.join(args.split_dir, f"D_k{k+1}_train.npz")
                if args.split_dir
                else None
            )
            if _presplit_file and os.path.exists(_presplit_file):
                log(f"Using pre-split D_k{k+1} files (held-out (k+1)-simplices)…")
                splits, train_pairs = pairs_from_presplit(
                    args.split_dir,
                    k,
                    n_k,
                    neg_ratio=args.neg_ratio,
                    seed=seed,
                    max_test=args.max_test_pairs,
                    max_train=args.max_train_pairs,
                )
            else:
                log(
                    f"[skip] k={k}: D_k{k+1}_train.npz not found"
                    + (f" in {args.split_dir}" if args.split_dir else "")
                    + " — run prepare_splits.py first (Hodge fallback removed to "
                    "prevent silent task switch: held-out coface pred ≠ Hodge adj pred)"
                )
                continue
        test_pos = splits["test"]["pos"]
        test_neg = splits["test"]["neg"]

        if len(test_pos) == 0 or len(test_neg) == 0:
            log(
                f"[skip] k={k}: insufficient test pairs "
                f"({len(test_pos)} pos, {len(test_neg)} neg) — skipping level"
            )
            continue

        X_k = compute_level_features(args.data_dir, k, D_k1, D_k2)
        skip_fc = args.skip_feat_cosine or args.no_feat
        if X_k is not None and not skip_fc:
            log(f"\n=== feat_cosine_k{k} ===")
            auc, ap = feature_cosine_auc(X_k, test_pos, test_neg)
            results[f"feat_cosine_k{k}/dot"] = {"auc": auc, "ap": ap}
            log(f"  feat_cosine_k{k}/dot  AUC={auc:.4f}  AP={ap:.4f}")

        log(f"\n=== Structural baselines k={k} ===")
        gr = coface_baseline_scores(train_pairs, n_k, test_pos, test_neg, k)
        results.update(gr)

        embs_k = (base_embs or {}).get(k, {})
        if not embs_k:
            log(
                f"\n[warn] no precomputed embeddings for k={k}; "
                "skipping learned embedding probes"
            )
        _base_seed = int(getattr(args, "_base_embedding_seed", seed))
        for emb_name, emb_cpu in embs_k.items():
            log(f"\n=== {emb_name} (precomputed, base_seed={_base_seed}) ===")
            emb = emb_cpu.to(device)
            evaluate_embeddings(emb_name, emb, splits, args, device, results)

    if 1 in args.levels and not args.skip_ar and D_ops[0] is not None:
        _ar_walk_dir = (
            args.train_complex_dir
            or (
                os.path.join(args.split_dir, "train_complex_k1")
                if args.split_dir
                else None
            )
            or args.data_dir
        )
        _tc_dir = _ar_walk_dir
        _tc_D1_path = os.path.join(_tc_dir, "D_k1.npz")
        _tc_D2_path = os.path.join(_tc_dir, "D_k2.npz")
        _L1_train = None
        if os.path.exists(_tc_D1_path):
            _B1 = sp.load_npz(_tc_D1_path).tocsr().astype(np.float64)
            _L1_train = _B1.T @ _B1
            if os.path.exists(_tc_D2_path):
                _B2 = sp.load_npz(_tc_D2_path).tocsr().astype(np.float64)
                _L1_train = _L1_train + (_B2 @ _B2.T)
            log(
                f"  [L1] built training Hodge L_1: shape={_L1_train.shape}, "
                f"nnz={_L1_train.nnz}"
            )
        else:
            log(
                f"  [L1] D_k1.npz not found in {_tc_dir}, using single-positive fallback"
            )

        for (
            _mdl,
            _margs,
            _mnk,
            _moffs,
            _mmask,
            _mlabel,
        ) in _slm_models:
            if str(getattr(_margs, "objective", "") or "").lower() == "mlm":
                continue
            log(f"\n=== {_mlabel} k=1 AR next-edge prediction ===")
            ar_batcher = build_full_batcher(
                _margs, _ar_walk_dir, _mnk, _moffs, _mmask, device
            )
            ar_results = evaluate_edge_next_step_prediction(
                _mdl,
                ar_batcher,
                int(D_ops[0].shape[1]),
                int(_moffs[1]),
                args.n_ar_batches,
                device,
                L_k=_L1_train,
                ctx_len=int(getattr(args, "ar_ctx_len", 32)),
            )
            results.update(ar_results)

    args.seed = _orig_seed
    return results


def main():
    args = parse_args()
    if args.recompute_embeddings_per_seed:
        args.precompute_embeddings = False
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)




    _tc_dir_override = args.train_complex_dir
    if _tc_dir_override is None and args.split_dir and len(args.levels) == 1:
        _tc_dir_override = os.path.join(
            args.split_dir, f"train_complex_k{args.levels[0]}"
        )
        if not os.path.isdir(_tc_dir_override):
            _tc_dir_override = None
    if args.train_complex_dir and len(args.levels) > 1:
        log(
            f"[warn] --train_complex_dir={args.train_complex_dir!r} is fixed for all "
            f"levels {args.levels}. SLM vocab is loaded from this single directory. "
            f"For correct multilevel evaluation, omit --train_complex_dir and let "
            f"the script auto-derive train_complex_k{{k}} per level from --split_dir."
        )

    def _load_bundle(ckpt_path):
        if not ckpt_path:
            return None
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(ckpt_path)
        mdl, mdl_args, nk, offs, mask = load_slm_model(
            ckpt_path, args.data_dir, device, model_data_dir=_tc_dir_override
        )
        if args.eval_k0_no_stay is not None:
            setattr(mdl_args, "eval_k0_no_stay", int(args.eval_k0_no_stay))
            log(f"[eval-override] k0_no_stay={int(args.eval_k0_no_stay)}")
        if _tc_dir_override:
            log(f"[model] vocab loaded from train_complex: {_tc_dir_override}")
        obj = str(getattr(mdl_args, "objective", "") or "").strip().lower()
        label = {"mlm": "slm_mlm", "sgns": "slm_sgns"}.get(obj, "slm_ar")
        return (mdl, mdl_args, nk, offs, mask, label)

    _slm_models = []
    for _cp in [args.ckpt, args.ckpt_mlm]:
        _b = _load_bundle(_cp)
        if _b is not None:
            _slm_models.append(_b)

    model = slm_args_loaded = n_k_all = offs_all = MASK_ID = None
    if _slm_models:
        model, slm_args_loaded, n_k_all, offs_all, MASK_ID = _slm_models[0][:5]

    D_ops: Dict[int, Optional[sp.spmatrix]] = {}
    for k in range(3):
        path = os.path.join(args.data_dir, f"D_k{k+1}.npz")
        D_ops[k] = sp.load_npz(path).tocsc() if os.path.exists(path) else None
    D_k1 = D_ops[0]
    D_k2 = D_ops[1]

    n_seeds = max(1, args.n_seeds)
    all_results: List[dict] = []

    if n_seeds > 1 and args.precompute_embeddings and not args.split_dir:
        log(
            "[warn] --n_seeds without --split_dir changes the k=0 train/test "
            "positive split per seed, but learned embeddings are precomputed "
            "once with the base seed. Use --split_dir for fixed held-out splits "
            "when reusing embeddings across seeds."
        )

    base_embs = None
    if args.precompute_embeddings:

        base_embs = _build_base_embeddings(
            args.seed, args, device, _slm_models, D_ops, _tc_dir_override
        )
    else:
        log(
            "[eval] precompute_embeddings disabled: learned embeddings will be "
            "rebuilt for each seed (old evaluator compatibility)"
        )

    for _si in range(n_seeds):
        _seed = args.seed + _si
        if n_seeds > 1:
            log(f"\n{'#'*65}")
            log(f"### Seed {_si+1}/{n_seeds}  (seed={_seed})")
            log(f"{'#'*65}")
        seed_base_embs = base_embs
        if seed_base_embs is None:
            seed_base_embs = _build_base_embeddings(
                _seed, args, device, _slm_models, D_ops, _tc_dir_override
            )
        _r = _eval_one_seed(
            _seed,
            args,
            device,
            _slm_models,
            D_ops,
            _tc_dir_override,
            base_embs=seed_base_embs,
        )
        all_results.append(_r)

    all_keys = sorted({k for r in all_results for k in r})
    agg: Dict[str, dict] = {}
    for key in all_keys:
        aucs = [r[key]["auc"] for r in all_results if key in r]
        aps = [r[key]["ap"] for r in all_results if key in r]
        agg[key] = {
            "auc": float(np.mean(aucs)),
            "auc_std": float(np.std(aucs)) if len(aucs) > 1 else 0.0,
            "ap": float(np.mean(aps)),
            "ap_std": float(np.std(aps)) if len(aps) > 1 else 0.0,
            "n": len(aucs),
        }

    seed_tag = f"  [{n_seeds} seeds, base={args.seed}]" if n_seeds > 1 else ""
    log("\n" + "=" * 75)
    log(f"{'Method':<38}  {'dot AUC':>10}  {'dot AP':>8}{seed_tag}")
    log("-" * 75)

    def _flag(name):
        if any(
            x in name
            for x in ("slm_ar_walk", "slm_mlm_walk", "slm_sgns_walk", "slm_walk")
        ):
            return "  ← SLM walk"
        if any(
            x in name
            for x in (
                "slm_ar_mixedwalk",
                "slm_mlm_mixedwalk",
                "slm_sgns_mixedwalk",
                "slm_mixedwalk",
            )
        ):
            return "  ← SLM mixed"
        if any(
            x in name for x in ("slm_ar_tokemb", "slm_mlm_tokemb", "slm_sgns_tokemb")
        ):
            return "  ← SLM tok.weight"
        if "simplex2vec" in name:
            return "  ← S2Vec"
        if "node2vec" in name:
            return "  ← baseline"
        if "gae" in name and "slm" not in name:
            return "  ← baseline"
        if "feat_cosine" in name:
            return "  ← feat baseline"
        return ""

    def _fmt(key_base: str, metric: str = "auc") -> str:
        """Format mean±std for a given base key and metric (auc or ap)."""
        entry = agg.get(key_base)
        if entry is None:
            return f"{'—':>10}"
        val = entry[metric]
        std = entry[f"{metric}_std"]
        if n_seeds > 1:
            return f"{val:6.4f}±{std:.3f}"
        return f"{val:>10.4f}"

    for level in args.levels:
        prefix_order = [
            f"feat_cosine_k{level}",
            f"common_cofaces_k{level}",
            f"jaccard_k{level}",
            f"adamic_adar_k{level}",
            f"node2vec_k{level}",
            f"gae_k{level}",
            f"simplex2vec_k{level}",
            f"slm_ar_tokemb_k{level}",
            f"slm_mlm_tokemb_k{level}",
            f"slm_sgns_tokemb_k{level}",
            f"slm_ar_walk_k{level}",
            f"slm_mlm_walk_k{level}",
            f"slm_sgns_walk_k{level}",
            f"slm_ar_mixedwalk_k{level}",
            f"slm_mlm_mixedwalk_k{level}",
            f"slm_sgns_mixedwalk_k{level}",
            f"slm_walk_k{level}",
        ]
        shown = False
        for pfx in prefix_order:
            dot_key = f"{pfx}/dot"
            plain_key = pfx
            has_dot = dot_key in agg
            has_plain = plain_key in agg
            if not (has_dot or has_plain):
                continue
            if not shown:
                log(f"  --- k={level}: {LEVEL_LABEL.get(level,'')} ---")
                shown = True
            flag = _flag(pfx)
            if has_dot:
                dot_str = _fmt(dot_key) if has_dot else f"{'—':>10}"
                dot_ap = _fmt(dot_key, "ap") if has_dot else f"{'—':>8}"
                log(f"  {pfx:<38}  {dot_str}  {dot_ap}{flag}")
            else:
                val_str = _fmt(plain_key)
                log(f"  {pfx:<38}  {val_str}  {'—':>8}{flag}")

    if "edge_seq/ar" in agg:
        r = all_results[0]["edge_seq/ar"]
        log(
            f"  {'edge_seq/ar':<38}  {'—':>10}  "
            f"MRR={r.get('mrr',0):.4f}  H@1={r.get('hit1',0):.4f}"
            f"  H@10={r.get('hit10',0):.4f}  ← k=1 AR"
        )
    log("=" * 75)

    _tag = str(getattr(args, "results_tag", "") or "").strip()
    _suffix = ("_" + _tag) if _tag else ""
    _dataset_name = os.path.basename(os.path.normpath(args.data_dir)) or "dataset"
    _results_dir = os.path.join(os.getcwd(), "out", "results")
    os.makedirs(_results_dir, exist_ok=True)
    csv_path = os.path.join(
        _results_dir, f"{_dataset_name}_link_pred_results{_suffix}.csv"
    )
    with open(csv_path, "w") as f:
        f.write("method,auc,auc_std,ap,ap_std,n_seeds\n")
        for method, res in sorted(agg.items()):
            f.write(
                f"{method},{res['auc']:.6f},{res['auc_std']:.6f},"
                f"{res['ap']:.6f},{res['ap_std']:.6f},{res['n']}\n"
            )
    log(f"\nResults saved to {csv_path}")


if __name__ == "__main__":
    main()
