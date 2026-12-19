"""Hodge random walks and skip-gram embeddings for the Simplex2Vec baseline."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_hodge_laplacian(train_complex_dir: str, k: int) -> Optional[sp.csr_matrix]:
    """
    Build the k-th Hodge Laplacian from the training complex.
      L_k = B_k^T @ B_k  +  B_{k+1} @ B_{k+1}^T
    where B_k = D_list[k-1] (signed boundary, shape n_{k-1} x n_k).

    k=0: L_0 = B_1 @ B_1^T (no lower boundary for nodes)
    k=1: L_1 = B_1^T @ B_1 + B_2 @ B_2^T
    k=2: L_2 = B_2^T @ B_2  (no B_3 in most datasets; lower-only approximation)
    """
    from src.slm_utils import load_D_list

    D_list = load_D_list(train_complex_dir, kmax=3)


    B = {m + 1: D_list[m] for m in range(len(D_list)) if D_list[m] is not None}




    if k == 0:
        if 1 not in B:
            log(f"  [warn] B_1 not found — cannot build L_0")
            return None
        B1 = B[1].astype(np.float64)
        L = B1 @ B1.T
    elif k == 1:
        if 1 not in B:
            log(f"  [warn] B_1 not found — cannot build L_1")
            return None
        B1 = B[1].astype(np.float64)
        L = B1.T @ B1
        if 2 in B:
            B2 = B[2].astype(np.float64)
            L = L + B2 @ B2.T
        else:
            log(f"  [warn] B_2 not found — L_1 uses lower part only")
    elif k == 2:
        if 2 not in B:
            log(f"  [warn] B_2 not found — cannot build L_2")
            return None
        B2 = B[2].astype(np.float64)
        L = B2.T @ B2
        if 3 in B:
            B3 = B[3].astype(np.float64)
            L = L + B3 @ B3.T
        else:
            log(
                f"  [note] B_3 not found — L_2 uses lower (B_2^T B_2) part only "
                f"(extension beyond original Simplex2Vec)"
            )
    else:
        log(f"  [warn] k={k} not supported")
        return None

    return L.tocsr()


def build_transition_table(
    L: sp.csr_matrix,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Precompute cumulative |L| transition weights per column (for O(log n) sampling).
    Returns (indptr, indices, cumw) where cumw[indptr[s]:indptr[s+1]] are
    cumulative off-diagonal |L_k(j,s)| weights for column s.
    Diagonal entries are excluded (self-loops not included in transitions).
    """
    L_csc = L.tocsc().astype(np.float64)
    n = L_csc.shape[0]
    indptr = np.zeros(n + 1, dtype=np.int64)
    indices_list = []
    cumw_list = []

    for s in range(n):
        i0, i1 = int(L_csc.indptr[s]), int(L_csc.indptr[s + 1])
        nbr_idx = L_csc.indices[i0:i1]
        nbr_val = np.abs(L_csc.data[i0:i1])

        mask = nbr_idx != s
        nbr_idx = nbr_idx[mask]
        nbr_val = nbr_val[mask]
        if len(nbr_val) > 0:
            cw = np.cumsum(nbr_val)
            indices_list.append(nbr_idx)
            cumw_list.append(cw)
            indptr[s + 1] = indptr[s] + len(nbr_idx)
        else:
            indptr[s + 1] = indptr[s]

    indices = (
        np.concatenate(indices_list) if indices_list else np.empty(0, dtype=np.int64)
    )
    cumw = np.concatenate(cumw_list) if cumw_list else np.empty(0, dtype=np.float64)
    return indptr, indices.astype(np.int64), cumw


def run_walks(
    indptr: np.ndarray,
    indices: np.ndarray,
    cumw: np.ndarray,
    n: int,
    seq_len: int,
    walks_per_simplex: int,
    restart_prob: float,
    rng: np.random.Generator,
) -> List[List[str]]:
    """
    Generate Simplex2Vec walk corpus.
    For each simplex s, start `walks_per_simplex` random walks of length `seq_len`.
    At each step: with prob restart_prob restart from current start simplex;
    otherwise sample neighbor j ∝ |L_k(j,s)|.
    Dead-end (no neighbors): restart.
    """
    corpus: List[List[str]] = []
    for start in range(n):
        i0 = int(indptr[start])
        i1 = int(indptr[start + 1])
        has_nbrs = i1 > i0
        for _ in range(walks_per_simplex):
            seq = []
            s = start
            for _ in range(seq_len):
                seq.append(str(s))
                if (not has_nbrs) or rng.random() < restart_prob:
                    s = start
                    continue
                ci0 = int(indptr[s])
                ci1 = int(indptr[s + 1])
                if ci0 == ci1:
                    s = start
                    continue
                r = rng.random() * cumw[ci1 - 1]
                j = int(np.searchsorted(cumw[ci0:ci1], r))
                j = min(j, ci1 - ci0 - 1)
                s = int(indices[ci0 + j])
            corpus.append(seq)
    return corpus


def train_word2vec(
    corpus: List[List[str]],
    vector_size: int,
    window: int,
    negative: int,
    epochs: int,
    workers: int,
    seed: int,
    batches_per_epoch: int = 500,
    batch_size: int = 2048,
):
    """Batched skip-gram W2V in PyTorch — no gensim, no threads, no SLURM deadlocks.

    Samples batches_per_epoch random (center, context) mini-batches per epoch
    instead of iterating all pairs, keeping memory and time bounded.
    """
    import torch
    import torch.nn as nn

    N = len(corpus)
    log(
        f"  [s2v] training Word2Vec (PyTorch) on {N} seqs: "
        f"size={vector_size}, window={window}, epochs={epochs}"
    )

    vocab_size = max(int(t) for seq in corpus for t in seq) + 1

    int_corpus = [np.array([int(t) for t in seq], dtype=np.int32) for seq in corpus]
    seq_lens = np.array([len(s) for s in int_corpus], dtype=np.int64)

    freq = np.zeros(vocab_size, dtype=np.float64)
    for seq in int_corpus:
        np.add.at(freq, seq, 1.0)
    freq = freq**0.75
    freq /= freq.sum()
    noise_prob = freq.astype(np.float32)

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(
        f"  [s2v] device={device}, vocab={vocab_size}, "
        f"batches_per_epoch={batches_per_epoch}, batch_size={batch_size}"
    )

    E_in = nn.Embedding(vocab_size, vector_size, sparse=True).to(device)
    E_out = nn.Embedding(vocab_size, vector_size, sparse=True).to(device)
    nn.init.uniform_(E_in.weight, -0.5 / vector_size, 0.5 / vector_size)
    nn.init.constant_(E_out.weight, 0.0)
    opt = torch.optim.SparseAdam(
        list(E_in.parameters()) + list(E_out.parameters()), lr=0.025
    )

    for epoch in range(epochs):
        ep_loss = 0.0
        for _ in range(batches_per_epoch):

            seq_idx = rng.integers(0, N, size=batch_size)
            ctr = np.empty(batch_size, dtype=np.int32)
            ctx = np.empty(batch_size, dtype=np.int32)
            for b, si in enumerate(seq_idx):
                seq = int_corpus[si]
                L = len(seq)
                i = int(rng.integers(0, L))
                lo, hi = max(0, i - window), min(L, i + window + 1)
                js = [j for j in range(lo, hi) if j != i]
                j = js[int(rng.integers(0, len(js)))] if js else i
                ctr[b] = seq[i]
                ctx[b] = seq[j]

            c_idx = torch.from_numpy(ctr.astype(np.int64)).to(device)
            p_idx = torch.from_numpy(ctx.astype(np.int64)).to(device)
            n_idx = torch.from_numpy(
                rng.choice(
                    vocab_size, size=(batch_size, negative), p=noise_prob
                ).astype(np.int64)
            ).to(device)

            e_c = E_in(c_idx)
            e_p = E_out(p_idx)
            e_n = E_out(n_idx.view(-1)).view(
                batch_size, negative, vector_size
            )

            pos_loss = torch.nn.functional.logsigmoid((e_c * e_p).sum(-1))
            neg_loss = torch.nn.functional.logsigmoid(
                (-e_c.unsqueeze(1) * e_n).sum(-1)
            ).sum(-1)
            loss = -(pos_loss + neg_loss).mean()

            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item()

        log(f"  [s2v] epoch {epoch+1}/{epochs}  loss={ep_loss/batches_per_epoch:.4f}")

    emb_np = E_in.weight.detach().cpu().numpy()

    class _W2V:
        def __init__(self, emb, V):
            self._emb = emb
            self._V = V

        def __contains__(self, key):
            return 0 <= int(key) < self._V

        def __getitem__(self, key):
            return self._emb[int(key)]

        def __len__(self):
            return self._V

    class _WV:
        def __init__(self, emb, V):
            self.wv = _W2V(emb, V)

    m = _WV(emb_np, vocab_size)
    log(f"  [s2v] vocab={vocab_size}")
    return m


def extract_embeddings(w2v_model, n_k: int, vector_size: int) -> torch.Tensor:
    """Extract embeddings for simplices 0..n_k-1. Missing → zero vector."""
    emb = np.zeros((n_k, vector_size), dtype=np.float32)
    missing = 0
    for s in range(n_k):
        key = str(s)
        if key in w2v_model.wv:
            emb[s] = w2v_model.wv[key]
        else:
            missing += 1
    if missing:
        log(f"  [s2v] {missing}/{n_k} simplices missing from vocab (zero init)")
    return torch.from_numpy(emb)
