#!/usr/bin/env python3
"""
Build fair multi-level link-prediction splits for simplicial complexes.

Implements the upward-star holdout principle:
  To hold out a (k+1)-simplex tau fairly:
    - remove tau from training
    - remove every coface of tau (its entire upward star)
    - keep all faces of tau (downward-closed lower skeleton)

  K_train(k) = K \\ Up(H_{k+1})   where H_{k+1} = held-out (k+1)-simplices

This is done independently for each target level k, producing a separate
train_complex_k{k}/ directory per level.

Modes
-----
  --mode multilevel  (default)
      train_complex_k{k}/ contains:
        D_k1 ... D_k{k}    - full lower skeleton
        D_k{k+1}           - training columns only (H_{k+1} removed)
        D_k{k+2} ...       - upward-star removal cascaded upward

  --mode strict
      train_complex_k{k}/ contains only D_k1 ... D_k{k+1}
      (higher levels not included, for pure level-local evaluation)

Target levels
-------------
  --target_level 0   edge prediction only
  --target_level 1   triangle prediction only
  --target_level 2   tetrahedron prediction only
  --target_level all all levels up to kmax-1

Usage
-----
  python <script> --data_dir out/coauthor_cs --target_level 0

  python <script> --data_dir out/coauthor_cs --target_level all

Then:
  python <train-script> --data_dir out/coauthor_cs/split/train_complex_k0 ...

  python <eval-script> \\
      --ckpt   out/coauthor_cs/split/train_complex_k0/causal/best.pt \\
      --data_dir out/coauthor_cs \\
      --split_dir out/coauthor_cs/split \\
      --train_complex_dir out/coauthor_cs/split/train_complex_k0 \\
      --levels 0 --no_feat
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import numpy as np
import scipy.sparse as sp


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data_dir",
        required=True,
        help="Directory containing D_k1.npz, D_k2.npz, … X_k0.npy",
    )
    p.add_argument(
        "--out_dir", default=None, help="Output directory (default: <data_dir>/split)"
    )
    p.add_argument(
        "--target_level",
        default="0",
        help="Prediction level(s): 0, 1, 2, 3, or 'all' (default: 0)",
    )
    p.add_argument(
        "--mode",
        default="multilevel",
        choices=["strict", "multilevel"],
        help="strict: only D_k{k+1} in train_complex; "
        "multilevel: include higher levels with upward-star removal",
    )
    p.add_argument("--val_frac", type=float, default=0.05)
    p.add_argument("--test_frac", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--feature_source", default="auto", choices=["auto", "native", "log1p_degree"],
        help="auto reads build_metadata.json, otherwise preserves supplied features; "
        "log1p_degree recomputes structural features from the training edges only",
    )
    p.add_argument(
        "--kmax",
        type=int,
        default=3,
        help="Highest boundary operator index to consider (default: 3)",
    )
    return p.parse_args()


def _build_train_complex(
    data_dir: str,
    target_dir: str,
    target_k: int,
    idx_train_kp1: np.ndarray,
    kmax: int,
    mode: str,
) -> None:
    """
    Build train_complex for level-target_k link prediction.

    Keeps full D_k1 … D_k{target_k} (lower skeleton), uses only training
    columns for D_k{target_k+1}, and in multilevel mode cascades upward-star
    removal through D_k{target_k+2} and higher.

    Parameters
    ----------
    data_dir       : source data directory (full complex)
    target_dir     : output directory for this train complex
    target_k       : prediction level (0=edge, 1=triangle, 2=tet)
    idx_train_kp1  : sorted array of training column indices for D_k{target_k+1}
    kmax           : highest D_k index to consider
    mode           : 'strict' or 'multilevel'
    """
    os.makedirs(target_dir, exist_ok=True)
    prev_valid_cols = None

    for l in range(1, kmax + 1):
        path = os.path.join(data_dir, f"D_k{l}.npz")
        if not os.path.exists(path):
            if l <= target_k + 1:
                print(
                    f"    [warn] D_k{l}.npz not found — train_complex_k{target_k} "
                    f"will be incomplete"
                )
            break

        D = sp.load_npz(path).tocsc()

        if l <= target_k:

            sp.save_npz(os.path.join(target_dir, f"D_k{l}.npz"), D.tocsr())
            print(f"    D_k{l}: full  ({D.shape[0]} rows × {D.shape[1]} cols)")

        elif l == target_k + 1:

            D_tc = D[:, idx_train_kp1].tocsr()
            sp.save_npz(os.path.join(target_dir, f"D_k{l}.npz"), D_tc)
            prev_valid_cols = idx_train_kp1
            print(
                f"    D_k{l}: {D.shape[1]} → {len(idx_train_kp1)} train cols "
                f"({D.shape[1] - len(idx_train_kp1)} held out)"
            )

            if mode == "strict":
                print(f"    (strict mode: stopping at D_k{l})")
                break

        else:




            D_restr = D.tocsr()[prev_valid_cols, :].tocsc()
            full_nnz = np.diff(D.indptr)
            restr_nnz = np.diff(D_restr.indptr)
            valid = np.where(full_nnz == restr_nnz)[0]
            D_out = D_restr[:, valid].tocsr()
            sp.save_npz(os.path.join(target_dir, f"D_k{l}.npz"), D_out)
            n_dropped = D.shape[1] - len(valid)
            print(
                f"    D_k{l}: {D.shape[1]} → {len(valid)} valid cols "
                f"({n_dropped} in upward star of held-out simplices)"
            )
            prev_valid_cols = valid


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(args.data_dir, "split")
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    if args.target_level == "all":
        target_levels = list(range(args.kmax))
    else:
        target_levels = [int(args.target_level)]

    for k in target_levels:
        print(f"\n{'='*60}")
        print(
            f"=== Target level k={k}  "
            f"(hold out D_k{k+1} columns, mode={args.mode}) ==="
        )
        print(f"{'='*60}")

        path = os.path.join(args.data_dir, f"D_k{k+1}.npz")
        if not os.path.exists(path):
            print(f"[skip] D_k{k+1}.npz not found in {args.data_dir}")
            continue

        D = sp.load_npz(path).tocsc()
        n_kp1 = D.shape[1]

        perm = rng.permutation(n_kp1)
        n_test = int(n_kp1 * args.test_frac)
        n_val = int(n_kp1 * args.val_frac)
        n_train = n_kp1 - n_val - n_test

        idx_train = np.sort(perm[:n_train])
        idx_val = np.sort(perm[n_train : n_train + n_val])
        idx_test = np.sort(perm[n_train + n_val :])

        print(
            f"  D_k{k+1}: {n_kp1} (k+1)-simplices  →  "
            f"{n_train} train / {n_val} val / {n_test} test"
        )

        for suffix, idx in [("train", idx_train), ("val", idx_val), ("test", idx_test)]:
            sp.save_npz(
                os.path.join(out_dir, f"D_k{k+1}_{suffix}.npz"), D[:, idx].tocsr()
            )

        np.savez(
            os.path.join(out_dir, f"split_meta_k{k}.npz"),
            idx_train=idx_train,
            idx_val=idx_val,
            idx_test=idx_test,
            val_frac=np.float64(args.val_frac),
            test_frac=np.float64(args.test_frac),
            seed=np.int64(args.seed),
            target_level=np.int64(k),
        )
        print(f"  Metadata → {out_dir}/split_meta_k{k}.npz")

        target_dir = os.path.join(out_dir, f"train_complex_k{k}")
        print(f"  Building train_complex_k{k}/ …")
        _build_train_complex(
            args.data_dir, target_dir, k, idx_train, args.kmax, args.mode
        )

        feature_source = args.feature_source
        metadata_path = os.path.join(args.data_dir, "build_metadata.json")
        if feature_source == "auto":
            if os.path.exists(metadata_path):
                with open(metadata_path) as f:
                    feature_source = json.load(f).get("feature_source", "native")
            else:
                feature_source = "native"
        if feature_source == "log1p_degree":
            D1 = sp.load_npz(os.path.join(target_dir, "D_k1.npz"))
            degree = np.asarray(abs(D1).sum(axis=1), dtype=np.float32)
            x = np.log1p(degree)
            x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-6)
            np.save(os.path.join(target_dir, "X_k0.npy"), x)
            print("  Recomputed X_k0 from training edges only")

        for fname in ["X_k0.npy", "Y_k0.npy"]:
            if fname == "X_k0.npy" and feature_source == "log1p_degree":
                continue
            src = os.path.join(args.data_dir, fname)
            dst = os.path.join(target_dir, fname)
            if os.path.exists(src):
                shutil.copy2(src, dst)
                print(f"  Copied {fname} → train_complex_k{k}/")

        print(f"\n  train_complex_k{k}/ : {target_dir}")
        print(f"  Next steps:")
        print(f"    Train SLM : --data_dir {target_dir}")
        print(
            f"    Eval k={k}  : --data_dir {args.data_dir} "
            f"--split_dir {out_dir} "
            f"--train_complex_dir {target_dir} "
            f"--levels {k}"
        )

    print(f"\nSplit directory: {out_dir}")


if __name__ == "__main__":
    main()
