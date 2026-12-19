#!/usr/bin/env python3
"""Linear NC with the seeded 60/20/20 node split and current embeddings.

Reuses the SLM checkpoint; fits baseline embeddings per seed on the LP training
complex. Validation node labels and test node labels never enter probe fitting.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import eval_link_prediction as lp


def node_split(n, seed):
    idx = np.random.default_rng(seed).permutation(n)
    n_train, n_val = int(n * 0.6), int(n * 0.2)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def probe(emb, labels, seed):
    train, _, test = node_split(len(labels), seed)
    x = emb.detach().float().cpu().numpy()
    if x.shape[0] != len(labels) or not np.isfinite(x).all():
        raise ValueError("Invalid embedding rows or non-finite values")
    clf = make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=5000, solver="lbfgs", multi_class="auto", random_state=seed))
    clf.fit(x[train], labels[train])
    pred = clf.predict(x[test])
    return {"acc": float(accuracy_score(labels[test], pred)),
            "f1": float(f1_score(labels[test], pred, average="macro", zero_division=0))}


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--validate_only", action="store_true")
    extra, rest = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    args = lp.parse_args()
    if args.levels != [0] or not args.split_dir or not args.train_complex_dir:
        raise ValueError("Require --levels 0, --split_dir and --train_complex_dir")
    if not args.no_feat or args.skip_walk:
        raise ValueError("Require structure-only evaluation with walk embeddings")
    args.skip_mixedwalk = True
    args.skip_ar = True
    labels = np.load(Path(args.data_dir) / "Y_k0.npy").astype(int)
    if labels.ndim != 1 or (labels < 0).any():
        raise ValueError("This protocol requires one valid label for every node")
    seeds = list(range(args.seed, args.seed + args.n_seeds))
    if not seeds:
        raise ValueError("At least one seed is required")
    for path in (args.ckpt, Path(args.split_dir) / "D_k1_train.npz",
                 Path(args.train_complex_dir) / "D_k1.npz"):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    required = {"slm_sgns_tokemb_k0", "slm_sgns_walk_k0"}
    if not args.skip_gae:
        required.add("gae_k0")
    if not args.skip_s2v:
        required.add("simplex2vec_k0")
    if not args.skip_node2vec:
        from torch_geometric.nn import Node2Vec
        Node2Vec(torch.tensor([[0, 1], [1, 0]]), embedding_dim=8,
                 walk_length=4, context_size=2, num_nodes=2)
        required.add("node2vec_k0")
    if extra.validate_only:
        print("Preflight passed: labels, inputs and split sizes",
              [len(x) for x in node_split(len(labels), seeds[0])], flush=True)
        return

    out = Path(extra.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    protocol = {"dataset": Path(args.data_dir).name, "checkpoint": str(Path(args.ckpt).resolve()),
                "probe": "StandardScaler + LogisticRegression(lbfgs, max_iter=5000)",
                "node_split": "default_rng(seed).permutation(n): 60/20/20, no stratification",
                "validation_labels_used": False, "seeds": seeds, "std_ddof": 0,
                "embeddings": "recomputed per seed; SLM checkpoint reused; structure-only",
                "evaluation_args": vars(args).copy(), "labelled_nodes": len(labels)}
    protocol_path = out / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Output directory belongs to a different protocol")
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    device = torch.device(args.device)
    model, margs, nk, offs, mask = lp.load_slm_model(
        args.ckpt, args.data_dir, device, model_data_dir=args.train_complex_dir)
    if args.eval_k0_no_stay is not None:
        margs.eval_k0_no_stay = args.eval_k0_no_stay
    models = [(model, margs, nk, offs, mask, "slm_sgns")]
    d_ops = {0: sp.load_npz(Path(args.data_dir) / "D_k1.npz").tocsc(), 1: None, 2: None}
    all_results = []
    for seed in seeds:
        path = out / f"seed_{seed}.json"
        if path.exists():
            result = json.loads(path.read_text())
        else:
            margs.seed = seed
            embs = lp._build_base_embeddings(seed, args, device, models, d_ops,
                                            args.train_complex_dir)[0]
            if set(embs) != required:
                raise RuntimeError(f"Incomplete methods: {sorted(embs)}")
            train, val, test = node_split(len(labels), seed)
            np.savez(out / f"split_{seed}.npz", train=train, val=val, test=test)
            result = {name: probe(emb, labels, seed) for name, emb in embs.items()}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2) + "\n")
            tmp.replace(path)
            del embs
        if set(result) != required or not all(np.isfinite(r[m]) and 0 <= r[m] <= 1
                                             for r in result.values() for m in ("acc", "f1")):
            raise ValueError(f"Invalid per-seed results: {path}")
        all_results.append(result)
        print(f"Completed seed {seed}: {result}", flush=True)
    rows = []
    for name in sorted(required):
        row = {"method": name, "n_seeds": len(seeds)}
        for metric in ("acc", "f1"):
            values = [r[name][metric] for r in all_results]
            row[metric] = float(np.mean(values))
            row[metric + "_std"] = float(np.std(values)) if len(values) > 1 else 0.0
        rows.append(row)
    with (out / "results.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "acc", "acc_std", "f1", "f1_std", "n_seeds"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
