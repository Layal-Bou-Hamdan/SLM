#!/usr/bin/env python3
"""
Build simplicial complexes from Benson et al. ScHoLP datasets.
These datasets contain directly-observed simplices (e.g., email recipients,
physical contacts), not clique-inferred complexes.

Source: https://github.com/arbenson/ScHoLP-Data
"""

import sys
import os
import argparse
import json
import gzip
import tempfile
import urllib.request
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy import sparse

# Import helpers from tu_build_phase1
sys.path.insert(0, str(Path(__file__).parent))
from tu_build_phase1 import unique_sorted_tuples, boundary_matrix, zscore, save_npz_csr, atomic_pickle


def facets_to_complex_upto_k(node_ids, facets, kmax, id_offset=0):
    """
    Build a downward-closed simplicial complex from facets (hyperedges).

    Args:
        node_ids: Full node universe (0-indexed local IDs), independent of
                  nodes in facets (for handling isolated nodes).
        facets: Iterable of iterables of local node IDs (each is one observed simplex).
        kmax: Maximum dimension (k) to construct.
        id_offset: Global ID offset for all nodes.

    Returns:
        List of length kmax+1, where level k contains sorted tuples of size k+1.
    """
    S0 = sorted({(id_offset + int(v),) for v in node_ids})
    Sk_all = [S0]

    for r in range(2, kmax + 2):
        Cr = []
        for f in facets:
            f = sorted(set(int(v) for v in f))
            if len(f) >= r:
                for comb in combinations(f, r):
                    Cr.append([id_offset + v for v in comb])
        Sk_all.append(unique_sorted_tuples(Cr))
        if r == kmax + 1:
            break

    # Pad with empty levels if needed
    while len(Sk_all) <= kmax:
        Sk_all.append([])

    return [[tuple(x) for x in level] for level in Sk_all[:kmax + 1]]


def read_gzip_ints(path):
    """Read space/newline-separated integers from gzipped file."""
    with gzip.open(path, "rt") as f:
        return [int(x) for x in f.read().split()]


def parse_scholp(nverts_path, simplices_path, times_path=None, max_facet_size=None):
    """
    Parse ScHoLP format:
    - nverts.txt.gz: one integer per line, # vertices in each simplex
    - simplices.txt.gz: space-separated vertex IDs (1-indexed)
    - times.txt.gz: (optional) one timestamp per simplex

    Returns:
        (n_nodes, facets)
    """
    nverts = read_gzip_ints(nverts_path)
    flat = read_gzip_ints(simplices_path)

    # Consistency check
    if sum(nverts) != len(flat):
        raise ValueError(
            f"Corrupt/truncated download: sum(nverts)={sum(nverts)} != len(flat)={len(flat)}"
        )

    # Parse times if provided (only for consistency check, not used downstream)
    if times_path:
        times = read_gzip_ints(times_path)
        if len(times) != len(nverts):
            raise ValueError(
                f"Times length {len(times)} != #simplices {len(nverts)}"
            )

    # Unpack flattened vertices into facets
    facets = []
    cursor = 0
    for m in nverts:
        if max_facet_size and m > max_facet_size:
            print(f"[warn] Skipping facet of size {m} (max_facet_size={max_facet_size})")
            cursor += m
            continue
        facet = [v - 1 for v in flat[cursor : cursor + m]]  # 1-indexed -> 0-indexed
        facets.append(facet)
        cursor += m

    # Determine node universe
    if not facets:
        raise ValueError("No facets found after parsing")
    n_nodes = max(v for f in facets for v in f) + 1

    print(f"[scholp] Parsed {len(facets)} simplices, {n_nodes} nodes")
    print(f"[scholp] Facet sizes: min={min(len(f) for f in facets)}, max={max(len(f) for f in facets)}")

    return n_nodes, facets


def main():
    parser = argparse.ArgumentParser(
        description="Build simplicial complex from ScHoLP dataset"
    )
    parser.add_argument("name", help="Dataset name (e.g., email-Enron, contact-high-school)")
    parser.add_argument("out_dir", help="Output directory")
    parser.add_argument("--raw_dir", default=None, help="Cache directory for raw files")
    parser.add_argument(
        "--download_url_base",
        default="https://raw.githubusercontent.com/arbenson/ScHoLP-Data/master",
        help="Base URL for ScHoLP data"
    )
    parser.add_argument("--kmax", type=int, default=3, help="Max dimension to build")
    parser.add_argument("--node_labels_gz", help="Path to node labels file (gzipped)")
    parser.add_argument("--log1p_degree", action="store_true", help="Use log1p degree features")
    parser.add_argument("--max_facet_size", type=int, default=None, help="Skip facets larger than this")

    args = parser.parse_args()

    # Setup cache directory
    if args.raw_dir is None:
        args.raw_dir = str(Path(__file__).parent / "scholp_raw" / args.name)
    Path(args.raw_dir).mkdir(parents=True, exist_ok=True)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    print(f"[scholp] Dataset: {args.name}")
    print(f"[scholp] Raw dir: {args.raw_dir}")
    print(f"[scholp] Output dir: {args.out_dir}")
    print(f"[scholp] kmax: {args.kmax}")

    # Download files (ScHoLP uses dataset-prefixed filenames)
    filenames_base = ["nverts", "simplices", "times"]
    for base in filenames_base:
        filename = f"{args.name}-{base}.txt.gz"
        local_path = Path(args.raw_dir) / filename
        if not local_path.exists():
            url = f"{args.download_url_base}/{args.name}/{filename}"
            print(f"[scholp] Downloading {filename}...")
            try:
                urllib.request.urlretrieve(url, local_path)
            except Exception as e:
                if base == "times":
                    print(f"[warn] Could not download times: {e}")
                else:
                    raise

    # Parse dataset
    nverts_path = Path(args.raw_dir) / f"{args.name}-nverts.txt.gz"
    simplices_path = Path(args.raw_dir) / f"{args.name}-simplices.txt.gz"
    times_path = Path(args.raw_dir) / f"{args.name}-times.txt.gz" if (Path(args.raw_dir) / f"{args.name}-times.txt.gz").exists() else None

    n_nodes, facets = parse_scholp(nverts_path, simplices_path, times_path, args.max_facet_size)

    # Build complex
    print(f"[scholp] Building complex up to k={args.kmax}...")
    S_k_all = facets_to_complex_upto_k(list(range(n_nodes)), facets, args.kmax)

    # Save simplices
    for k, S_k in enumerate(S_k_all):
        if S_k:
            S_k = np.array(S_k, dtype=np.int64)
            np.save(str(Path(args.out_dir) / f"S_k{k}.npy"), S_k)
            print(f"[scholp] S_k{k}: {len(S_k)} simplices, shape {S_k.shape}")

    # Build and save boundary matrices
    print(f"[scholp] Building boundary operators...")
    for k in range(1, args.kmax + 1):
        if S_k_all[k]:
            D_k = boundary_matrix(S_k_all[k - 1], S_k_all[k])
            save_npz_csr(Path(args.out_dir) / f"D_k{k}.npz", D_k)
            print(f"[scholp] D_k{k}: {D_k.shape}")

            # Verify D_k @ D_{k+1} == 0
            if k < args.kmax and S_k_all[k + 1]:
                D_k1 = boundary_matrix(S_k_all[k], S_k_all[k + 1])
                result = (D_k @ D_k1).nnz
                if result > 0:
                    print(f"[warn] D_k{k} @ D_k{k + 1} has {result} nonzeros (expected 0)")

    # Features: always use degree-based log1p (no native features in ScHoLP)
    print(f"[scholp] Building features...")
    deg_k0 = np.zeros(n_nodes, dtype=np.float32)
    for edge in S_k_all[1]:
        deg_k0[edge[0]] += 1
        deg_k0[edge[1]] += 1

    X_k0 = zscore(np.log1p(deg_k0).reshape(-1, 1))
    np.save(str(Path(args.out_dir) / "X_k0.npy"), X_k0)
    print(f"[scholp] X_k0: {X_k0.shape}, dtype {X_k0.dtype}")

    # Labels (optional): only if provided
    if args.node_labels_gz:
        print(f"[scholp] Loading labels from {args.node_labels_gz}...")
        Y_k0 = read_gzip_ints(args.node_labels_gz)
        Y_k0 = np.array(Y_k0[:n_nodes], dtype=np.int64)
        np.save(str(Path(args.out_dir) / "Y_k0.npy"), Y_k0)
        print(f"[scholp] Y_k0: {Y_k0.shape}, {len(np.unique(Y_k0))} classes")

    # Bookkeeping
    atomic_pickle({i: i for i in range(n_nodes)}, str(Path(args.out_dir) / "node2id.pkl"))
    graph_id = np.zeros(n_nodes, dtype=np.int64)
    np.save(str(Path(args.out_dir) / "graph_id_of_node.npy"), graph_id)

    (Path(args.out_dir) / "build_metadata.json").write_text(json.dumps({
        "builder": "scholp_build_phase1", "dataset": args.name,
        "raw_dir": str(Path(args.raw_dir).resolve()), "kmax": args.kmax,
        "max_facet_size": args.max_facet_size,
        "construction": "observed_facet_downward_closure",
        "feature_source": "log1p_degree",
        "simplex_counts": [len(s) for s in S_k_all],
    }, indent=2) + "\n")

    print(f"[scholp] Done. Output: {args.out_dir}")


if __name__ == "__main__":
    main()
