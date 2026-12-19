#!/usr/bin/env python3
"""
Build simplicial complexes from HyperGCN coauthorship hypergraphs.
These datasets contain directly-observed hyperedges (sets of paper co-authors),
not clique-inferred complexes.

Source: https://github.com/malllabiisc/HyperGCN/tree/master/data/coauthorship
Also used by AllSet: https://github.com/xnlu/AllSet
"""

import sys
import argparse
import json
import hashlib
import pickle
import urllib.request
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy import sparse
import scipy.sparse as sp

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


def load_hypergraph_pickles(raw_dir):
    """
    Load HyperGCN coauthorship hypergraph from pickle files.

    Critical: The node universe must come from features.shape[0], not from
    the union of nodes in hyperedges, to preserve isolated nodes.

    Returns:
        (node_ids, facets, features, labels) where features/labels may be None
    """
    features_path = Path(raw_dir) / "features.pickle"
    labels_path = Path(raw_dir) / "labels.pickle"
    hypergraph_path = Path(raw_dir) / "hypergraph.pickle"

    # Load features first to get full node count
    print(f"[hypergraph] Loading features from {features_path}...")
    features = pickle.load(open(features_path, "rb"))
    if sp.issparse(features):
        features = np.asarray(features.todense(), dtype=np.float32)
    else:
        features = np.asarray(features, dtype=np.float32)
    n_nodes = features.shape[0]
    print(f"[hypergraph] Features: {features.shape}")

    # Load labels
    print(f"[hypergraph] Loading labels from {labels_path}...")
    labels = pickle.load(open(labels_path, "rb"))
    labels = np.asarray(labels, dtype=np.int64)
    if len(labels) != n_nodes:
        raise ValueError(f"Label count {len(labels)} != feature count {n_nodes}")
    print(f"[hypergraph] Labels: {labels.shape}, {len(np.unique(labels))} classes")

    # Load hypergraph (dict of lists)
    print(f"[hypergraph] Loading hypergraph from {hypergraph_path}...")
    hypergraph = pickle.load(open(hypergraph_path, "rb"))
    facets = [list(dict.fromkeys(int(v) for v in he)) for he in hypergraph.values()]
    print(f"[hypergraph] Hyperedges: {len(facets)}")

    # Check how many nodes are actually in edges
    nodes_in_edges = set()
    for f in facets:
        nodes_in_edges.update(f)
    print(f"[hypergraph] Nodes in edges: {len(nodes_in_edges)} / {n_nodes} (isolated: {n_nodes - len(nodes_in_edges)})")

    node_ids = list(range(n_nodes))
    return node_ids, facets, features, labels


def main():
    parser = argparse.ArgumentParser(
        description="Build simplicial complex from HyperGCN coauthorship hypergraph"
    )
    parser.add_argument("name", choices=["cora"], help="Dataset name (cora)")
    parser.add_argument("out_dir", help="Output directory")
    parser.add_argument("--raw_dir", default=None, help="Cache directory for raw files")
    parser.add_argument(
        "--source_url_base",
        default="https://raw.githubusercontent.com/malllabiisc/HyperGCN/master/data/coauthorship",
        help="Base URL for HyperGCN data"
    )
    parser.add_argument("--kmax", type=int, default=3, help="Max dimension to build")
    parser.add_argument("--no_features", action="store_true", help="Use degree fallback instead of native features")
    parser.add_argument("--log1p_degree", action="store_true", help="Use log1p degree features")
    parser.add_argument("--max_facet_size", type=int, default=None, help="Skip facets larger than this")

    args = parser.parse_args()

    # Setup cache directory
    if args.raw_dir is None:
        args.raw_dir = str(Path(__file__).parent / "hypergraph_raw" / args.name)
    Path(args.raw_dir).mkdir(parents=True, exist_ok=True)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    paper_name = f"{args.name.upper()}-CA" if args.name in ["cora", "dblp"] else args.name
    print(f"[hypergraph] Dataset: {paper_name} ({args.name})")
    print(f"[hypergraph] Raw dir: {args.raw_dir}")
    print(f"[hypergraph] Output dir: {args.out_dir}")
    print(f"[hypergraph] kmax: {args.kmax}")

    # Verify the expected Cora files before unpickling.
    digests = {
        "features.pickle": "a20ab3c4903d6cf97d277f5ce8d26735e31d08c888cdd11e3f0a5bb78d7c0602",
        "hypergraph.pickle": "777d661210bdd122a4ce25284e07c6368e875a28122e75dca912c631db0935f6",
        "labels.pickle": "0e6edd0d971dde22c1116fa662362262163a7a6d557eafd60ac6857de4569527",
    }
    for filename in ["hypergraph.pickle", "features.pickle", "labels.pickle"]:
        local_path = Path(args.raw_dir) / filename
        if not local_path.exists():
            url = f"{args.source_url_base}/{args.name}/{filename}"
            print(f"[hypergraph] Downloading {filename}...")
            try:
                urllib.request.urlretrieve(url, local_path)
            except Exception as e:
                raise RuntimeError(f"Failed to download {filename}: {e}")

        if hashlib.sha256(local_path.read_bytes()).hexdigest() != digests[filename]:
            raise ValueError(f"Unexpected contents for {filename}")

    node_ids, facets, features, labels = load_hypergraph_pickles(args.raw_dir)
    n_nodes = len(node_ids)

    # Filter facets by size if requested
    if args.max_facet_size:
        orig_count = len(facets)
        facets = [f for f in facets if len(f) <= args.max_facet_size]
        if len(facets) < orig_count:
            print(f"[warn] Filtered from {orig_count} to {len(facets)} facets (max_facet_size={args.max_facet_size})")

    # Build complex
    print(f"[hypergraph] Building complex up to k={args.kmax}...")
    S_k_all = facets_to_complex_upto_k(node_ids, facets, args.kmax)

    # Save simplices
    for k, S_k in enumerate(S_k_all):
        if S_k:
            S_k = np.array(S_k, dtype=np.int64)
            np.save(str(Path(args.out_dir) / f"S_k{k}.npy"), S_k)
            print(f"[hypergraph] S_k{k}: {len(S_k)} simplices, shape {S_k.shape}")

    # Build and save boundary matrices
    print(f"[hypergraph] Building boundary operators...")
    for k in range(1, args.kmax + 1):
        if S_k_all[k]:
            D_k = boundary_matrix(S_k_all[k - 1], S_k_all[k])
            save_npz_csr(Path(args.out_dir) / f"D_k{k}.npz", D_k)
            print(f"[hypergraph] D_k{k}: {D_k.shape}")

            # Verify D_k @ D_{k+1} == 0
            if k < args.kmax and S_k_all[k + 1]:
                D_k1 = boundary_matrix(S_k_all[k], S_k_all[k + 1])
                result = (D_k @ D_k1).nnz
                if result > 0:
                    print(f"[warn] D_k{k} @ D_k{k + 1} has {result} nonzeros (expected 0)")

    # Features: use native or degree fallback
    print(f"[hypergraph] Processing features...")
    if args.no_features or args.log1p_degree:
        deg_k0 = np.zeros(n_nodes, dtype=np.float32)
        for edge in S_k_all[1]:
            deg_k0[edge[0]] += 1
            deg_k0[edge[1]] += 1
        X_k0 = zscore(np.log1p(deg_k0).reshape(-1, 1))
        print(f"[hypergraph] Using degree features (log1p): {X_k0.shape}")
    else:
        X_k0 = zscore(features)
        print(f"[hypergraph] Using native features: {X_k0.shape}")

    np.save(str(Path(args.out_dir) / "X_k0.npy"), X_k0)

    # Labels
    np.save(str(Path(args.out_dir) / "Y_k0.npy"), labels)
    print(f"[hypergraph] Y_k0: {labels.shape}, {len(np.unique(labels))} classes")

    # Bookkeeping
    atomic_pickle({i: i for i in range(n_nodes)}, str(Path(args.out_dir) / "node2id.pkl"))
    graph_id = np.zeros(n_nodes, dtype=np.int64)
    np.save(str(Path(args.out_dir) / "graph_id_of_node.npy"), graph_id)

    (Path(args.out_dir) / "build_metadata.json").write_text(json.dumps({
        "builder": "hypergraph_build_phase1", "dataset": args.name,
        "raw_dir": str(Path(args.raw_dir).resolve()), "kmax": args.kmax,
        "max_facet_size": args.max_facet_size,
        "construction": "observed_facet_downward_closure",
        "feature_source": "log1p_degree" if args.no_features or args.log1p_degree else "native",
        "simplex_counts": [len(s) for s in S_k_all],
    }, indent=2) + "\n")

    print(f"[hypergraph] Done. Output: {args.out_dir}")


if __name__ == "__main__":
    main()
