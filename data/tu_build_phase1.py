#!/usr/bin/env python3
"""
Build phase-1 simplicial complex data from graph datasets.

Loads TU, Coauthor, Amazon, WebKB, or WikipediaNetwork datasets, forms a
disjoint-union clique complex, and saves S_k, D_k, X_k0, and label artifacts.

Usage:
  python <script> DATASET_NAME path/to/out --loader tu --kmax 5
"""
import argparse, os
import numpy as np
import scipy.sparse as sp
import networkx as nx
import pickle


def save_npz_csr(path, M):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sp.save_npz(path, M.tocsr())


def atomic_pickle(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def zscore(X, eps=1e-6):
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    return (X - mu) / (sd + eps)


def node_label_array(data):
    y = getattr(data, "y", None)
    if y is None:
        return None
    y = y.detach().cpu().numpy() if hasattr(y, "detach") else np.asarray(y)
    if y.ndim == 0:
        y = y.reshape(1)
    elif y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    elif y.ndim > 1 and y.shape[0] == int(data.num_nodes):
        y = y.argmax(axis=1)
    else:
        y = y.reshape(-1)
    return y.astype(np.int64, copy=False)


def selected_node_indices(data, keep_lcc):
    from torch_geometric.utils import to_networkx

    G = to_networkx(data, to_undirected=True, remove_self_loops=True)
    if keep_lcc and G.number_of_nodes() > 0:
        components = list(nx.connected_components(G))
        if len(components) > 1:
            return sorted(max(components, key=len))
    return sorted(G.nodes())


def save_node_labels_if_available(ds, out, keep_lcc):
    Ys = []
    for gid, data in enumerate(ds):
        y = node_label_array(data)
        if y is None:
            print("[labels] skipped: dataset has no data.y")
            return

        selected = selected_node_indices(data, keep_lcc)
        if len(y) != int(data.num_nodes):
            print(
                f"[labels] skipped: graph {gid} has y shape {tuple(y.shape)}, "
                f"expected one label per node ({int(data.num_nodes)})"
            )
            return
        if selected and max(selected) >= len(y):
            print(f"[labels] skipped: graph {gid} label indices do not match nodes")
            return
        Ys.append(y[np.asarray(selected, dtype=np.int64)])

    if not Ys:
        print("[labels] skipped: no graphs")
        return

    Y0 = np.concatenate(Ys, axis=0).astype(np.int64, copy=False)
    np.save(os.path.join(out, "Y_k0.npy"), Y0)
    print(f"[labels] Y_k0 shape={Y0.shape} classes={np.unique(Y0).size}")


def boundary_matrix(Skm1, Sk):
    """Build the signed boundary matrix using the alternating face orientation."""
    idx_km1 = {tuple(s): i for i, s in enumerate(Skm1)}
    rows, cols, data = [], [], []
    for j, sig in enumerate(Sk):
        for i in range(len(sig)):
            face = tuple(sig[:i] + sig[i + 1 :])
            r = idx_km1.get(face, None)
            if r is None:
                continue
            rows.append(r)
            cols.append(j)
            data.append(1.0 if (i % 2 == 0) else -1.0)
    n_rows = len(Skm1)
    n_cols = len(Sk)
    if len(rows) == 0:
        return sp.csr_matrix((n_rows, n_cols))
    return sp.csr_matrix(
        (np.array(data, np.float32), (np.array(rows), np.array(cols))),
        shape=(n_rows, n_cols),
    )


def unique_sorted_tuples(list_of_lists):
    seen, out = set(), []
    for s in list_of_lists:
        t = tuple(sorted(s))
        if t not in seen:
            seen.add(t)
            out.append(list(t))
    out.sort()
    return [tuple(x) for x in out]


def clique_complex_upto_k(G, kmax, id_offset):
    """Build the clique complex up to kmax with a global node-id offset."""
    S0 = [(id_offset + int(v),) for v in G.nodes()]

    S1 = unique_sorted_tuples(
        [(id_offset + int(u), id_offset + int(v)) for u, v in G.edges()]
    )
    Sk_all = [S0, S1]

    cliques = list(nx.find_cliques(G))
    for r in range(3, kmax + 2):
        Cr = []
        for c in cliques:
            if len(c) >= r:
                from itertools import combinations

                for comb in combinations(c, r):
                    Cr.append([id_offset + int(v) for v in comb])
        Sk = unique_sorted_tuples(Cr)
        Sk_all.append(Sk)
        if r == kmax + 1:
            break

    while len(Sk_all) <= kmax:
        Sk_all.append([])

    Sk_all = [[tuple(x) for x in level] for level in Sk_all[: kmax + 1]]
    return Sk_all


def main():
    from torch_geometric.utils import to_networkx

    ap = argparse.ArgumentParser(
        description="Convert TUDataset to phase1_A format (disjoint-union clique complex)"
    )
    ap.add_argument(
        "name",
        type=str,
        help="Dataset name, e.g., MUTAG, REDDIT-MULTI-5K, CS, Physics, Computers, Photo",
    )
    ap.add_argument("out_dir", type=str)
    ap.add_argument(
        "--loader",
        choices=["tu", "coauthor", "amazon", "webkb", "wikipedia"],
        default="tu",
        help="Dataset loader: 'tu'=TUDataset, 'coauthor'=Coauthor, 'amazon'=Amazon, 'webkb'=WebKB (Texas/Wisconsin/Cornell), 'wikipedia'=WikipediaNetwork (chameleon/squirrel)",
    )
    ap.add_argument("--root", type=str, default="data/TUD")
    ap.add_argument("--kmax", type=int, default=5)
    ap.add_argument(
        "--use_node_x",
        action="store_true",
        help="use dataset node features if present; else degree",
    )
    ap.add_argument(
        "--log1p_degree",
        action="store_true",
        help="apply log1p to degree feature if no x",
    )
    ap.add_argument(
        "--max_graphs",
        type=int,
        default=0,
        help="debug: cap number of graphs (0 = all); ignored for coauthor/amazon",
    )
    ap.add_argument(
        "--keep_lcc",
        action="store_true",
        help="keep only largest connected component per graph (removes isolated nodes)",
    )
    args = ap.parse_args()

    if args.loader == "coauthor":
        from torch_geometric.datasets import Coauthor

        _ds = Coauthor(args.root, name=args.name)
        ds = [_ds[0]]
        print(
            f"[load] Coauthor({args.name}): single graph, nodes={ds[0].num_nodes}, edges={ds[0].num_edges}"
        )
    elif args.loader == "amazon":
        from torch_geometric.datasets import Amazon

        _ds = Amazon(args.root, name=args.name)
        ds = [_ds[0]]
        print(
            f"[load] Amazon({args.name}): single graph, nodes={ds[0].num_nodes}, edges={ds[0].num_edges}"
        )
    elif args.loader == "webkb":
        from torch_geometric.datasets import WebKB

        _ds = WebKB(args.root, name=args.name)
        ds = [_ds[0]]
        print(
            f"[load] WebKB({args.name}): single graph, nodes={ds[0].num_nodes}, edges={ds[0].num_edges}"
        )
    elif args.loader == "wikipedia":
        from torch_geometric.datasets import WikipediaNetwork

        _ds = WikipediaNetwork(args.root, name=args.name)
        ds = [_ds[0]]
        print(
            f"[load] WikipediaNetwork({args.name}): single graph, nodes={ds[0].num_nodes}, edges={ds[0].num_edges}"
        )
    else:
        from torch_geometric.datasets import TUDataset

        ds = TUDataset(args.root, name=args.name)
        if args.max_graphs > 0:
            ds = ds[: args.max_graphs]

    out = os.path.abspath(args.out_dir)
    os.makedirs(out, exist_ok=True)

    all_S = [[] for _ in range(args.kmax + 1)]
    node2id = {}
    graph_id_of_node = []
    global_n0 = 0
    print(
        f"[build] dataset={args.name} graphs={len(ds)} kmax={args.kmax} keep_lcc={args.keep_lcc}"
    )

    total_nodes_original = 0
    total_nodes_after_lcc = 0
    graphs_with_multiple_components = 0

    for gid, data in enumerate(ds):
        G = to_networkx(data, to_undirected=True, remove_self_loops=True)
        total_nodes_original += G.number_of_nodes()

        if args.keep_lcc and G.number_of_nodes() > 0:
            components = list(nx.connected_components(G))
            if len(components) > 1:
                graphs_with_multiple_components += 1
                lcc = max(components, key=len)
                G = G.subgraph(lcc).copy()

        total_nodes_after_lcc += G.number_of_nodes()

        mapping = {v: i for i, v in enumerate(sorted(G.nodes()))}
        G = nx.relabel_nodes(G, mapping, copy=True)

        Sk_levels = clique_complex_upto_k(G, args.kmax, id_offset=global_n0)

        for k in range(args.kmax + 1):
            all_S[k].extend(Sk_levels[k])

        n_g = G.number_of_nodes()
        for i in range(n_g):
            node2id[f"g{gid}_v{i}"] = global_n0 + i
            graph_id_of_node.append(gid)
        global_n0 += n_g

    graph_id_of_node = np.asarray(graph_id_of_node, dtype=np.int64)
    atomic_pickle(node2id, os.path.join(out, "node2id.pkl"))
    np.save(os.path.join(out, "graph_id_of_node.npy"), graph_id_of_node)

    if args.keep_lcc:
        removed = total_nodes_original - total_nodes_after_lcc
        pct = 100.0 * removed / max(1, total_nodes_original)
        print(
            f"[lcc] graphs_with_multiple_components={graphs_with_multiple_components}/{len(ds)}"
        )
        print(
            f"[lcc] nodes: {total_nodes_original} -> {total_nodes_after_lcc} (removed {removed}, {pct:.2f}%)"
        )

    for k in range(args.kmax + 1):
        Sk = (
            np.array(all_S[k], dtype=np.int64)
            if len(all_S[k]) > 0
            else np.zeros((0, k + 1), np.int64)
        )
        np.save(os.path.join(out, f"S_k{k}.npy"), Sk)
        print(f"[simplices] k={k} count={Sk.shape[0]}")

    for k in range(1, args.kmax + 1):
        Skm1 = [list(t) for t in all_S[k - 1]]
        Sk = [list(t) for t in all_S[k]]
        Dk = boundary_matrix(Skm1, Sk)
        save_npz_csr(os.path.join(out, f"D_k{k}.npz"), Dk)

        absD = abs(Dk).tocsr()
        np.save(
            os.path.join(out, f"deg_rows_Dk{k}.npy"),
            np.asarray(absD.sum(axis=1)).ravel().astype(np.float32),
        )
        np.save(
            os.path.join(out, f"deg_cols_Dk{k}.npy"),
            np.asarray(absD.sum(axis=0)).ravel().astype(np.float32),
        )
        print(f"[boundary] D_k{k} shape={Dk.shape} nnz={Dk.nnz}")

    if args.use_node_x:
        feats = []
        for data in ds:
            if data.x is None:
                feats = None
                break
        if feats is not None:

            Xs = []
            for data in ds:
                G = to_networkx(data, to_undirected=True, remove_self_loops=True)
                x = data.x.cpu().numpy().astype(np.float32)

                if args.keep_lcc and G.number_of_nodes() > 0:
                    components = list(nx.connected_components(G))
                    if len(components) > 1:
                        lcc = max(components, key=len)

                        lcc_indices = sorted(list(lcc))
                        x = x[lcc_indices]
                Xs.append(x)
            X0 = np.concatenate(Xs, axis=0).astype(np.float32, copy=False)
        else:
            X0 = None
    else:
        X0 = None

    if X0 is None:

        deg = np.zeros((global_n0, 1), np.float32)
        cursor = 0
        for data in ds:
            G = to_networkx(data, to_undirected=True, remove_self_loops=True)

            if args.keep_lcc and G.number_of_nodes() > 0:
                components = list(nx.connected_components(G))
                if len(components) > 1:
                    lcc = max(components, key=len)
                    G = G.subgraph(lcc).copy()
            mapping = {v: i for i, v in enumerate(G.nodes())}
            G = nx.relabel_nodes(G, mapping, copy=True)
            d = np.array(
                [G.degree(i) for i in range(G.number_of_nodes())], dtype=np.float32
            ).reshape(-1, 1)
            if args.log1p_degree:
                d = np.log1p(d).astype(np.float32)
            n = d.shape[0]
            deg[cursor : cursor + n] = d
            cursor += n
        X0 = deg

    X0 = zscore(X0).astype(np.float32, copy=False)
    np.save(os.path.join(out, "X_k0.npy"), X0)
    print(
        f"[features] X_k0 shape={X0.shape} from {'dataset.x' if args.use_node_x and X0 is not None else 'degree'}"
    )
    save_node_labels_if_available(ds, out, args.keep_lcc)
    print("[done] phase1_A ready.")


if __name__ == "__main__":
    main()
