"""
Random-walk sampling over multi-level simplicial complexes.

Provides utilities for mapping global simplex ids to levels and sampling
oriented walks across boundary and coboundary neighborhoods.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict
import numpy as np
import scipy.sparse as sp
import torch
import time
import copy
from concurrent.futures import ThreadPoolExecutor


def _total_nodes(offs, n_k) -> int:
    offs = np.asarray(offs, dtype=np.int64)
    n_k = np.asarray(n_k, dtype=np.int64)
    if len(offs) >= len(n_k):
        return int(offs[len(n_k) - 1] + n_k[-1])
    return int(n_k.sum())


def gid_to_k_s(gid: int, offs: np.ndarray) -> Tuple[int, int]:
    k = int(np.searchsorted(offs[1:], gid, side="right"))
    s = int(gid - offs[k])
    return k, s


def _col_src_tgt_from_B1(B1_csc: sp.csc_matrix) -> Tuple[np.ndarray, np.ndarray]:
    """
    Given oriented incidence B1 (n0 x n1), each edge-column should have exactly two nonzeros:
      -1 at source node, +1 at target node.
    Returns src[e], tgt[e] arrays of length n1.
    """
    n0, n1 = B1_csc.shape
    src = np.empty(n1, dtype=np.int32)
    tgt = np.empty(n1, dtype=np.int32)

    indptr, indices, data = B1_csc.indptr, B1_csc.indices, B1_csc.data
    for e in range(n1):
        i0, i1 = indptr[e], indptr[e + 1]
        rows = indices[i0:i1]
        vals = data[i0:i1]
        if rows.size != 2:
            raise ValueError(f"B1 column {e} has {rows.size} nonzeros; expected 2.")
        a, b = int(rows[0]), int(rows[1])
        va, vb = float(vals[0]), float(vals[1])
        if np.sign(va) == np.sign(vb):
            raise ValueError(
                f"B1 column {e} has same-signed entries {va}, {vb}; expected opposite signs."
            )
        if va < vb:
            src[e], tgt[e] = (a, b) if va < 0 else (b, a)
        else:
            src[e], tgt[e] = (b, a) if vb < 0 else (a, b)
    return src, tgt


@dataclass
class Batch:
    input_ids: torch.LongTensor
    pos2simp: torch.LongTensor
    levels: torch.LongTensor

    orients: torch.LongTensor


class MultiKRandomWalkBatcher:
    def __init__(
        self,
        D_list,
        n_k,
        offs,
        seq_len: int,
        batch_tokens: int,
        device,
        reset_id: int,
        seed: int = 123,
        k_choices: Optional[List[int]] = None,
        restart_prob: float = 0.0,
        root_sampling: str = "uniform_level",
        max_stay_frac: float = 0.5,
        enable_k2_extension: bool = True,
        D_top_extra=None,
        level_prob_floor: Optional[Dict[int, float]] = None,


        geom_alpha: Optional[List[float]] = None,
        fixed_simplex_weights: Optional[Dict[int, np.ndarray]] = None,

        lower_upper_mix=(0.5, 0.5),
        forbid_immediate_backtrack=False,
        k0_no_stay: bool = False,
        walk_type: str = "hodge_signed",
        **_legacy_kwargs,
    ):
        self.device = device
        self.seq_len = int(seq_len)
        self.batch_tokens = int(batch_tokens)
        self.reset_id = int(reset_id)
        self.max_stay_frac = float(max_stay_frac)
        self.restart_prob = float(np.clip(restart_prob, 0.0, 1.0))
        self.enable_k2_extension = bool(enable_k2_extension)
        self.k0_no_stay = bool(k0_no_stay)
        self.walk_type = str(walk_type)
        if self.walk_type not in ("hodge_signed", "ordinary_unsigned"):
            raise ValueError(f"Unknown walk_type: {self.walk_type}")



        _ga = np.array(
            geom_alpha if geom_alpha is not None else [0.25, 0.25, 0.25, 0.25],
            dtype=np.float64,
        )
        if _ga.size < 4:
            _ga = np.pad(_ga, (0, 4 - _ga.size), constant_values=0.0)
        _ga = _ga[:4]
        _ga_sum = float(_ga.sum())
        if _ga_sum <= 0.0:
            _ga = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
        else:
            _ga /= _ga_sum
        self._geom_alpha = _ga

        self.n_k = np.asarray(n_k, dtype=np.int64)
        self.kmax = int(len(self.n_k) - 1)
        self.offs = np.asarray(offs, dtype=np.int64)
        if len(self.offs) < len(self.n_k):
            raise ValueError("offs shorter than n_k")
        self.Ntot = _total_nodes(self.offs, self.n_k)

        self.root_sampling = str(root_sampling)
        if self.root_sampling not in (
            "uniform_gid",
            "uniform_level",
            "stratified_level",
        ):
            raise ValueError(
                "root_sampling must be one of: 'uniform_gid','uniform_level','stratified_level'"
            )
        self.rng = np.random.default_rng(int(seed))
        self.num_workers = max(0, int(_legacy_kwargs.get("num_workers", 0)))
        self._neighbor_cache_max = max(
            0, int(_legacy_kwargs.get("neighbor_cache_size", 200000))
        )
        self._neighbor_cache: Dict[int, np.ndarray] = {}
        self._neighbor_cache_order: List[int] = []


        self.D_list = list(D_list)
        self.D_up = []
        self.D_down = []
        for D in self.D_list:
            if D is None or D is Ellipsis:
                self.D_up.append(None)
                self.D_down.append(None)
            else:
                self.D_up.append(D.tocsr())
                self.D_down.append(D.tocsc())


        self.D_top_extra_up = None
        self.D_top_extra_down = None
        if D_top_extra is not None:
            self.D_top_extra_up = D_top_extra.tocsr()
            self.D_top_extra_down = D_top_extra.tocsc()

        if k_choices is None:
            ks = []
            for k in (0, 1, 2):
                if k <= self.kmax and int(self.n_k[k]) > 0:
                    if k == 2 and not self.enable_k2_extension:
                        continue
                    ks.append(k)
            self._root_k_choices = np.asarray(ks, dtype=np.int64)
        else:
            self._root_k_choices = np.asarray(
                [int(k) for k in k_choices], dtype=np.int64
            )
        if self._root_k_choices.size == 0:
            raise ValueError("No valid k choices")

        self.level_prob_floor = (
            dict(level_prob_floor) if level_prob_floor is not None else {}
        )

        wt = np.ones(int(self._root_k_choices.size), dtype=np.float64)
        p = wt / wt.sum()

        if self.level_prob_floor:
            p = self._apply_level_floors(self._root_k_choices, p, self.level_prob_floor)

        self._root_k_probs = p

        if self.walk_type == "ordinary_unsigned":
            if not self.D_list or self.D_list[0] is None:
                raise ValueError("ordinary_unsigned requires the training D_k1 matrix")
            self._ordinary_graphs = {}
            for level in self._root_k_choices:
                level = int(level)
                if level < 0 or level > self.kmax or int(self.n_k[level]) == 0:
                    raise ValueError(f"Invalid ordinary walk level: {level}")
                # At k>0 the vertices of the ordinary graph are k-simplices;
                # two vertices are adjacent when they share a (k-1)-face.
                index = max(0, level - 1)
                if index >= len(self.D_list) or self.D_list[index] is None:
                    raise ValueError(f"Missing boundary for ordinary walk level {level}")
                B = abs(self.D_list[index]).tocsr().astype(np.float32)
                adjacency = (B @ B.T if level == 0 else B.T @ B).tocsr()
                adjacency.setdiag(0)
                adjacency.eliminate_zeros()
                adjacency.sort_indices()
                self._ordinary_graphs[level] = (adjacency.indptr.copy(), adjacency.indices.copy())
            self._w_simp = {}
            self._laplacian_cache = {}
            self._geom_cache = {}
            self.level_counts = np.zeros(self.kmax + 1, dtype=np.int64)
            self.trans_counts = dict(move=0, reset=0, flip=0, deadend=0)
            return

        if fixed_simplex_weights is None:
            self._compute_simplex_weights()
        else:
            self._w_simp = {}
            for kk, ww in fixed_simplex_weights.items():
                kk = int(kk)
                ww = np.asarray(ww, dtype=np.float64).copy()
                if kk < 0 or kk > self.kmax:
                    continue
                if ww.shape[0] != int(self.n_k[kk]):
                    raise ValueError(
                        f"fixed_simplex_weights[{kk}] has length {ww.shape[0]}, "
                        f"expected {int(self.n_k[kk])}"
                    )
                self._w_simp[kk] = ww

            for kk in range(self.kmax + 1):
                if kk not in self._w_simp:
                    self._w_simp[kk] = np.ones(int(self.n_k[kk]), dtype=np.float64)

        self._build_laplacian_cache()

        self._build_geom_proposal_cache()


        self.level_counts = np.zeros(self.kmax + 1, dtype=np.int64)
        self.trans_counts = dict(move=0, reset=0, flip=0, deadend=0)

    @staticmethod
    def _seq_worker_generate(
        batcher: "MultiKRandomWalkBatcher",
        strat_k: Optional[int],
        seed: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict, np.ndarray]:
        worker = copy.copy(batcher)
        worker.rng = np.random.default_rng(int(seed))
        worker.level_counts = np.zeros_like(batcher.level_counts)
        worker.trans_counts = dict(move=0, reset=0, flip=0, deadend=0)
        gids, lv, ori = worker._generate_single_sequence(strat_k=strat_k)
        if worker.seq_len > 1:
            stay_frac = float(np.mean(gids[1:] == gids[:-1]))
            if stay_frac > worker.max_stay_frac:
                for _ in range(2):
                    gids, lv, ori = worker._generate_single_sequence(strat_k=strat_k)
                    stay_frac = float(np.mean(gids[1:] == gids[:-1]))
                    if stay_frac <= worker.max_stay_frac:
                        break
        return gids, lv, ori, worker.trans_counts, worker.level_counts

    @staticmethod
    def _apply_level_floors(
        ks: np.ndarray, probs: np.ndarray, floors: Dict[int, float]
    ) -> np.ndarray:
        """Ensure probs[k] >= floors[k] for specified k, renormalize others."""
        probs = probs.astype(np.float64, copy=True)
        K = len(ks)
        floor_arr = np.zeros(K, dtype=np.float64)
        for i, k in enumerate(ks.tolist() if hasattr(ks, "tolist") else list(ks)):
            if k in floors:
                floor_arr[i] = float(floors[k])
        floor_sum = float(floor_arr.sum())
        if floor_sum >= 1.0:
            floor_arr = floor_arr / max(1e-12, floor_sum)
            return floor_arr

        probs = np.maximum(probs, floor_arr)
        over = probs.sum() - 1.0
        if over <= 1e-12:
            return probs / probs.sum()

        free = floor_arr == 0.0
        free_mass = probs[free].sum()
        if free_mass <= 1e-12:
            return probs / probs.sum()

        probs[free] *= (free_mass - over) / free_mass
        probs = np.maximum(probs, floor_arr)
        return probs / probs.sum()

    def _build_laplacian_cache(self):
        """
        Precompute the weighted Hodge Laplacian for each level k:

          L_k^w = W_k B_k^T W_{k-1}^{-1} B_k  +  B_{k+1} W_{k+1} B_{k+1}^T W_k^{-1}

        where W_m = diag(w_m) are the recursive simplex weights from _compute_simplex_weights
        (paper eq. 16).  With these weights Corollary 5 guarantees ||L_k^w[:,j]||_1 ≤ 2 for
        every simplex j, making the Markov lift (P̂ = P̂₋ + P̂₊) column-stochastic.

        Falls back to the unweighted L_k = B_k^T B_k + B_{k+1} B_{k+1}^T when weights are
        unavailable (k=0 or top level without cofaces).

        Stored as flat CSR-like arrays with precomputed cumulative |entry| weights for
        O(log(degree)) sampling in _step_paper_walk.
        """
        t0 = time.time()
        self._laplacian_cache = {}
        w = getattr(self, "_w_simp", {})

        for k in range(self.kmax + 1):
            nk = int(self.n_k[k])
            if nk == 0:
                self._laplacian_cache[k] = None
                continue

            L = None
            wk = w.get(k)
            wkm1 = w.get(k - 1)
            wkp1 = w.get(k + 1)


            if k >= 1 and (k - 1) < len(self.D_list) and self.D_list[k - 1] is not None:
                Bk = self.D_list[k - 1].tocsr()
                use_w = (
                    k >= 1
                    and wk is not None
                    and len(wk) == nk
                    and wkm1 is not None
                    and len(wkm1) == int(self.n_k[k - 1])
                )
                if use_w:
                    inv_wkm1 = 1.0 / np.maximum(wkm1, 1e-12)

                    L_down = (sp.diags(wk) @ (Bk.T @ (sp.diags(inv_wkm1) @ Bk))).tocsr()
                else:
                    L_down = (Bk.T @ Bk).tocsr()
                L = L_down


            if k < len(self.D_list) and self.D_list[k] is not None:
                Bkp1 = self.D_list[k].tocsr()
                nkp1 = int(self.n_k[k + 1]) if (k + 1) <= self.kmax else Bkp1.shape[1]
                use_w = (
                    k >= 1
                    and wk is not None
                    and len(wk) == nk
                    and wkp1 is not None
                    and len(wkp1) == nkp1
                )
                if use_w:
                    inv_wk = 1.0 / np.maximum(wk, 1e-12)

                    L_up = ((Bkp1 @ sp.diags(wkp1) @ Bkp1.T) @ sp.diags(inv_wk)).tocsr()
                else:
                    L_up = (Bkp1 @ Bkp1.T).tocsr()
                if L is None:
                    L = L_up
                else:
                    L = (L + L_up).tocsr()

            if L is None:
                self._laplacian_cache[k] = None
                continue

            diag = np.array(L.diagonal(), dtype=np.float64)


            L.setdiag(0)
            L.eliminate_zeros()






            L_csc = L.tocsc()


            indptr = L_csc.indptr.astype(np.int64, copy=True)
            indices = L_csc.indices.astype(np.int32, copy=True)
            data = np.array(L_csc.data, dtype=np.float64)

            absw = np.abs(data)
            signs = np.sign(data).astype(np.int8)
            signs[signs == 0] = 1


            L_abs_csc = sp.csc_matrix((absw, indices, indptr), shape=(nk, nk))
            sum_abs_offdiag = np.asarray(
                L_abs_csc.sum(axis=0), dtype=np.float64
            ).ravel()




            col_l1 = diag + sum_abs_offdiag
            max_col_l1 = float(col_l1.max()) if col_l1.size else 0.0
            if k >= 1 and max_col_l1 > 2.000001:
                pass


            stayp = np.zeros(nk, dtype=np.float64)
            nonzero_diag = diag > 0
            stayp[nonzero_diag] = (
                1.0 - sum_abs_offdiag[nonzero_diag] / diag[nonzero_diag]
            )
            stayp = np.clip(stayp, 0.0, 1.0)



            nnz = absw.size
            if nnz > 0:
                full_cs = np.cumsum(absw)
                col_base = np.zeros(nk, dtype=np.float64)
                starts = indptr[:-1]
                mask = starts > 0
                col_base[mask] = full_cs[starts[mask] - 1]
                col_lengths = np.diff(indptr)
                elem_col = np.repeat(np.arange(nk, dtype=np.int64), col_lengths)
                cumw = full_cs - col_base[elem_col]
            else:
                cumw = np.empty(0, dtype=np.float64)

            self._laplacian_cache[k] = {
                "indptr": indptr,
                "indices": indices,
                "absw": absw,
                "signs": signs,
                "cumw": cumw,
                "diag": diag,
                "stayp": stayp,
            }

        _ = time.time() - t0

    def _build_geom_proposal_cache(self):
        """
        Precompute the Σ-even geometric proposal G for each level k ≥ 1.

        Paper eq. (5–6) EXACT construction — normalize-then-mix:

          P̂_geom^(0) = α₁ P(M↓^{(-,+)}) + α₂ P(M↓^{(+,-)})
                      + α₃ P(M↑^{(+,-)}) + α₄ P(M↑^{(-,+)})

        where P(M) = M · diag(M^⊤1)† means column-normalize EACH kernel FIRST,
        then mix with α weights.  (normalize-then-mix ≠ mix-then-normalize)

        The 4 kernels are defined in the lifted 2n-state space and collapsed to n×n
        via Σ-even symmetrisation.  The lifted boundary is B̂_k = (B_k | -B_k), so
        state (i,+) uses B_k[:,i] and state (i,-) uses -B_k[:,i].

        After the Σ-even collapse each kernel becomes a SAME-SIGN product:
          M↓^{(-,+)}[j,s] → Σ_f B_k^+[f,j]·B_k^+[f,s]/w(f) = (B_k^+)^T D^{-1} B_k^+  [α₁]
          M↓^{(+,-)}[j,s] → Σ_f B_k^-[f,j]·B_k^-[f,s]/w(f) = (B_k^-)^T D^{-1} B_k^-  [α₂]
          M↑^{(+,-)}[j,s] → Σ_τ B_{k+1}^+[j,τ]·B_{k+1}^+[s,τ]·w(τ) = B_{k+1}^+ D (B_{k+1}^+)^T  [α₃]
          M↑^{(-,+)}[j,s] → Σ_τ B_{k+1}^-[j,τ]·B_{k+1}^-[s,τ]·w(τ) = B_{k+1}^- D (B_{k+1}^-)^T  [α₄]
          (same-sign products: source and target use the SAME ± part of B)

        After Σ-even symmetrisation (averaging over source orientation σ):
          G[j,s] = α₁ P(M↓^{(-,+)})[j,s] + α₂ P(M↓^{(+,-)})[j,s]
                 + α₃ P(M↑^{(+,-)})[j,s] + α₄ P(M↑^{(-,+)})[j,s]
          Σ_j G[j,s] ≤ 1  (= 1 when all active kernels have non-zero column s)

        γ stored in cache dict as a local post-restriction self-loop mixture weight.
        At step time, after restricting to N(s) and renormalizing, the geometric
        proposal is mixed with δ_s:
          p^(s) = (1-γ) p_geom_local + γ δ_s
        where p_geom_local = G[:,s]|_{N(s)} / Z_restricted.
        If Z_restricted = 0, p^(s) = δ_s.

        k=0: orientation trivial; Laplacian-proportional shortcut used instead.
        """
        t0 = time.time()
        self._geom_cache = {}
        w = getattr(self, "_w_simp", {})
        alpha = self._geom_alpha

        def _col_normalize(M: sp.spmatrix) -> sp.csc_matrix:
            """P(M): column-normalize M (paper notation M·diag(M^⊤1)†).
            Zero columns remain zero.  Returns CSC with non-negative entries."""
            M_csc = M.tocsc().astype(np.float64)
            M_csc.data = np.maximum(M_csc.data, 0.0)
            M_csc.eliminate_zeros()
            col_sums = np.asarray(M_csc.sum(axis=0), dtype=np.float64).ravel()
            inv_col = np.zeros_like(col_sums, dtype=np.float64)
            np.divide(1.0, col_sums, out=inv_col, where=col_sums > 1e-12)
            col_lengths = np.diff(M_csc.indptr)
            if M_csc.nnz > 0:
                M_csc.data = M_csc.data * np.repeat(inv_col, col_lengths)
            return M_csc

        for k in range(self.kmax + 1):
            nk = int(self.n_k[k])
            if k == 0 or nk == 0:
                self._geom_cache[k] = None
                continue

            wkm1 = w.get(k - 1)
            wkp1 = w.get(k + 1)











            M_lmm = None
            M_lpp = None
            if (k - 1) < len(self.D_list) and self.D_list[k - 1] is not None:
                Bk = self.D_list[k - 1].tocsr().astype(np.float64)
                Bk_pos = sp.csr_matrix(
                    (np.maximum(Bk.data, 0.0), Bk.indices.copy(), Bk.indptr.copy()),
                    shape=Bk.shape,
                )
                Bk_neg = sp.csr_matrix(
                    (np.maximum(-Bk.data, 0.0), Bk.indices.copy(), Bk.indptr.copy()),
                    shape=Bk.shape,
                )
                Bk_pos.eliminate_zeros()
                Bk_neg.eliminate_zeros()
                if wkm1 is not None and len(wkm1) == int(self.n_k[k - 1]):
                    D_inv = sp.diags(1.0 / np.maximum(wkm1, 1e-12))

                    M_lmm = Bk_pos.T @ D_inv @ Bk_pos
                    M_lpp = Bk_neg.T @ D_inv @ Bk_neg
                else:
                    M_lmm = Bk_pos.T @ Bk_pos
                    M_lpp = Bk_neg.T @ Bk_neg





            M_upp = None
            M_umm = None
            if k < len(self.D_list) and self.D_list[k] is not None:
                Bkp1 = self.D_list[k].tocsr().astype(np.float64)
                Bkp1_pos = sp.csr_matrix(
                    (
                        np.maximum(Bkp1.data, 0.0),
                        Bkp1.indices.copy(),
                        Bkp1.indptr.copy(),
                    ),
                    shape=Bkp1.shape,
                )
                Bkp1_neg = sp.csr_matrix(
                    (
                        np.maximum(-Bkp1.data, 0.0),
                        Bkp1.indices.copy(),
                        Bkp1.indptr.copy(),
                    ),
                    shape=Bkp1.shape,
                )
                Bkp1_pos.eliminate_zeros()
                Bkp1_neg.eliminate_zeros()
                nkp1 = Bkp1.shape[1]
                if wkp1 is not None and len(wkp1) == nkp1:
                    D_kp1 = sp.diags(wkp1)

                    M_upp = Bkp1_pos @ D_kp1 @ Bkp1_pos.T
                    M_umm = Bkp1_neg @ D_kp1 @ Bkp1_neg.T
                else:
                    M_upp = Bkp1_pos @ Bkp1_pos.T
                    M_umm = Bkp1_neg @ Bkp1_neg.T






            kernels = [
                (M_lmm, float(alpha[0])),
                (M_lpp, float(alpha[1])),
                (M_upp, float(alpha[2])),
                (M_umm, float(alpha[3])),
            ]
            G = None
            for (M_raw, a) in kernels:
                if M_raw is None or a <= 0.0:
                    continue
                P = _col_normalize(M_raw)
                term = P * a
                G = term if G is None else G + term

            if G is None:
                self._geom_cache[k] = None
                continue

            G = G.tocsc()
            G.data = np.maximum(G.data, 0.0)
            G.eliminate_zeros()

            indptr = G.indptr.astype(np.int64, copy=True)
            indices = G.indices.astype(np.int32, copy=True)
            data = np.array(G.data, dtype=np.float64)
            col_sums = np.asarray(G.sum(axis=0), dtype=np.float64).ravel()

            nnz = data.size
            if nnz > 0:
                full_cs = np.cumsum(data)
                col_base = np.zeros(nk, dtype=np.float64)
                starts = indptr[:-1]
                mask = starts > 0
                col_base[mask] = full_cs[starts[mask] - 1]
                col_lengths = np.diff(indptr)
                elem_col = np.repeat(np.arange(nk, dtype=np.int64), col_lengths)
                cumw = full_cs - col_base[elem_col]
            else:
                cumw = np.empty(0, dtype=np.float64)

            self._geom_cache[k] = {
                "indptr": indptr,
                "indices": indices,
                "data": data,
                "cumw": cumw,
                "col_sums": col_sums,
            }

        _ = time.time() - t0

    def _compute_simplex_weights(self):
        """
        Compute per-simplex weights w_k for k = 0,...,kmax via the recursive rule
        from the paper (eq. 16 / weight-rule box):

          w_d(η) = 1  for all η at the top dimension d
          w_m(α) = max((m+2) · d_m^{↑,w}(α),  1)   for m = d-1, d-2, ..., 0

        where d_m^{↑,w}(α) = Σ_{β ⊃ α} w_{m+1}(β)  (weighted upper degree, eq. 15).

        These weights guarantee ||L_k[:,i]||_1 ≤ 2 for every simplex i at every level k
        (Proposition 3 / Corollary 5 in the paper), so the Markov lift is
        column-stochastic without any additional ad-hoc damping (no log1p needed).

        Results stored in self._w_simp: dict[int → np.ndarray of length n_k].
        """
        self._w_simp = {}

        d = self.kmax
        while d > 0 and int(self.n_k[d]) == 0:
            d -= 1

        self._w_simp[d] = np.ones(int(self.n_k[d]), dtype=np.float64)

        for m in range(d - 1, -1, -1):
            nm = int(self.n_k[m])
            if nm == 0:
                self._w_simp[m] = np.empty(0, dtype=np.float64)
                continue


            if m >= len(self.D_list) or self.D_list[m] is None:

                self._w_simp[m] = np.ones(nm, dtype=np.float64)
                continue

            w_next = self._w_simp[m + 1]
            Bm1 = self.D_list[m].tocsr()
            if Bm1.shape[1] != len(w_next):
                self._w_simp[m] = np.ones(nm, dtype=np.float64)
                continue

            abs_Bm1 = sp.csr_matrix(
                (
                    np.ones(Bm1.nnz, dtype=np.float64),
                    Bm1.indices.copy(),
                    Bm1.indptr.copy(),
                ),
                shape=Bm1.shape,
            )
            d_up_w = np.asarray(abs_Bm1.dot(w_next), dtype=np.float64).ravel()
            self._w_simp[m] = np.maximum((m + 2) * d_up_w, 1.0)

        for k in range(self.kmax + 1):
            if k not in self._w_simp:
                self._w_simp[k] = np.ones(int(self.n_k[k]), dtype=np.float64)

    def set_epoch(self, epoch: int):
        return

    def _sample_root_fixed_k(self, k: int) -> int:
        nk = int(self.n_k[k])
        if nk <= 0:
            raise ValueError(f"empty level k={k}")
        return int(self.rng.integers(0, nk))

    def _sample_k_for_sequence(self, strat_k: Optional[int] = None) -> int:
        if strat_k is not None:
            return int(strat_k)
        if self.root_sampling in ("uniform_level", "stratified_level"):
            return int(self.rng.choice(self._root_k_choices, p=self._root_k_probs))
        gid = int(self.rng.integers(0, self.Ntot))
        k, _ = gid_to_k_s(gid, self.offs)
        if k not in set(self._root_k_choices.tolist()):
            k = int(self.rng.choice(self._root_k_choices, p=self._root_k_probs))
        return k

    def _faces_of_with_sign(self, k: int, s: int) -> Tuple[np.ndarray, np.ndarray]:
        if k <= 0:
            return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int8)
        D = self.D_down[k - 1]
        if D is None:
            return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int8)
        i0, i1 = D.indptr[s], D.indptr[s + 1]
        if i0 == i1:
            return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int8)
        u = D.indices[i0:i1].astype(np.int32, copy=False)
        sg = np.sign(D.data[i0:i1]).astype(np.int8, copy=False)
        sg[sg == 0] = 1
        return u, sg

    def _cofaces_of_with_sign(self, k: int, s: int) -> Tuple[np.ndarray, np.ndarray]:
        if k < 0 or k >= len(self.D_up):
            return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int8)
        D = self.D_up[k]
        if D is None:
            return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int8)
        i0, i1 = D.indptr[s], D.indptr[s + 1]
        if i0 == i1:
            return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int8)
        c = D.indices[i0:i1].astype(np.int32, copy=False)
        sg = np.sign(D.data[i0:i1]).astype(np.int8, copy=False)
        sg[sg == 0] = 1
        return c, sg

    def _step_paper_walk(
        self, k: int, s: int, sigma: int
    ) -> Tuple[int, int, bool, str]:
        """
        Paper's exact construction (Theorem 4 + eq. 5–6).

        ── Full lifted kernel ──────────────────────────────────────────────────────
          P̂ = P̂₋ + P̂₊                                        (Theorem 4)

          P̂₋ = −¼ V L_k^w V^T  (Σ-odd forced part, column sum = 0):
            P̂₋[(i,σ')|(s,σ)] = −¼ σ σ' L_k^w[i,s]

          P̂₊ = (U ; U)  (Σ-even free part, column sum = ½):
            u^(s)(i) = ¼|L[i,s]| + ρ_s · p^(s)(i)
            ρ_s = ½ − ¼‖L[:,s]‖₁  ≥ 0   (Corollary 5: ‖L[:,s]‖₁ ≤ 2)
            Σ_i u^(s)(i) = ¼‖L[:,s]‖₁ + ρ_s = ½  ✓

        ── Geometric proposal p^(s) (eq. 5–6, exact paper construction) ──────────
          P̂_geom^(0) = α₁ P(M↓^{(-,+)}) + α₂ P(M↓^{(+,-)})
                      + α₃ P(M↑^{(+,-)}) + α₄ P(M↑^{(-,+)})
          where P(M) = M diag(M^⊤1)† (column-normalize each kernel first, then mix).

          Σ-even collapse (lifted 2n→n): each kernel reduces to a SAME-SIGN product:
            M↓^{(-,+)} → (B_k^+)^T D^{-1} B_k^+,  M↓^{(+,-)} → (B_k^-)^T D^{-1} B_k^-
            M↑^{(+,-)} → B_{k+1}^+ D (B_{k+1}^+)^T,  M↑^{(-,+)} → B_{k+1}^- D (B_{k+1}^-)^T
            G[i,s] = α₁ P(M↓^{(-,+)})[i,s] + … + α₄ P(M↑^{(-,+)})[i,s]
            (precomputed in _geom_cache)

        ── Local post-restriction smoothing ────────────────────────────────────────
          After restricting G[:,s] to N(s)={i:L[i,s]≠0}∪{s} and renormalizing:
            p_geom_local = G[:,s]|_{N(s)} / Z_restricted
          Mix with δ_s (self-loop at source) via weight γ:
            p^(s) = (1-γ) p_geom_local + γ δ_s
          If Z_restricted = 0 (degenerate column), p^(s) = δ_s.

        ── Sampling (k≥1) ──────────────────────────────────────────────────────────
          1. Get G column s from cache.
          2. Restrict to N(s); renormalize; mix with δ_s at weight γ → p^(s).
          3. Build 2u^(s)(i) = ½|L[i,s]| + 2ρ_s · p^(s)(i)  over N(s).
             Total = ½‖L[:,s]‖₁ + 2ρ_s = 1  ✓
          4. Sample target simplex i from 2u^(s).
          5. p_force(i) = ½ + |L[i,s]|/(4·2u^(s)(i)) ∈ [½,1].
          6. Orientation: forced_ori = −sign(L[i,s])·σ with prob p_force(i).

        k=0: orientation trivial (sigma≡+1); Laplacian-proportional shortcut.
        """




        if k == 0:
            cache = self._laplacian_cache.get(0)
            if cache is None:
                return s, sigma, False, "deadend"
            i0 = int(cache["indptr"][s])
            i1 = int(cache["indptr"][s + 1])
            offdiag_mass = float(cache["cumw"][i1 - 1]) if i0 < i1 else 0.0
            if self.k0_no_stay:

                if offdiag_mass <= 0.0:
                    return s, sigma, False, "deadend"
                r = self.rng.random() * offdiag_mass
            else:
                diag_s = float(cache["diag"][s])
                if i0 == i1 and diag_s <= 0.0:
                    return s, sigma, False, "deadend"
                col_l1_norm = diag_s + offdiag_mass
                r = self.rng.random() * col_l1_norm
                if r < diag_s:
                    return s, sigma, False, "stay"
                r -= diag_s
            if i0 == i1:
                return s, 1, True, "move"
            deg = i1 - i0
            j = min(max(int(np.searchsorted(cache["cumw"][i0:i1], r)), 0), deg - 1)
            s_new = int(cache["indices"][i0 + j])
            return s_new, 1, True, "move"

        gcache = self._geom_cache.get(k)
        lcache = self._laplacian_cache.get(k)

        if lcache is not None:
            li0 = int(lcache["indptr"][s])
            li1 = int(lcache["indptr"][s + 1])
            diag_s = float(lcache["diag"][s])
            l_idx = lcache["indices"][li0:li1]
            l_abs = lcache["absw"][li0:li1]
            l_sgn = lcache["signs"][li0:li1]
            l_offdiag = float(lcache["cumw"][li1 - 1]) if li0 < li1 else 0.0
            col_l1_norm = diag_s + l_offdiag
        else:
            diag_s = col_l1_norm = 0.0
            l_idx = l_abs = l_sgn = np.empty(0, dtype=np.int32)

        if gcache is not None:
            gi0 = int(gcache["indptr"][s])
            gi1 = int(gcache["indptr"][s + 1])
            g_idx = gcache["indices"][gi0:gi1]
            g_dat = gcache["data"][gi0:gi1]
        else:
            g_idx = np.empty(0, dtype=np.int32)
            g_dat = np.empty(0, dtype=np.float64)


        rho_s = max(0.0, 0.5 - 0.25 * col_l1_norm)











        n_g = len(g_idx)
        absL_aligned = np.zeros(n_g, dtype=np.float64)
        sgn_aligned = np.zeros(n_g, dtype=np.int8)
        in_L_support = np.zeros(n_g, dtype=bool)

        l_only_idx = np.empty(0, dtype=np.int32)
        l_only_abs = np.empty(0, dtype=np.float64)
        l_only_sgn = np.empty(0, dtype=np.int8)

        if len(l_idx) > 0:
            if n_g == 0:
                positions = np.zeros(len(l_idx), dtype=np.int64)
                valid = np.zeros(len(l_idx), dtype=bool)
            else:
                positions = np.searchsorted(g_idx, l_idx)
                valid = positions < n_g
                matched = np.zeros_like(valid)
                matched[valid] = g_idx[positions[valid]] == l_idx[valid]
                valid &= matched
            if np.any(valid):
                absL_aligned[positions[valid]] = l_abs[valid]
                sgn_aligned[positions[valid]] = l_sgn[valid]
                in_L_support[positions[valid]] = True

            not_valid = ~valid
            l_only_idx = l_idx[not_valid].astype(np.int32)
            l_only_abs = l_abs[not_valid]
            l_only_sgn = l_sgn[not_valid].astype(np.int8)


        diag_j = int(np.searchsorted(g_idx, s))
        diag_in_g = diag_j < n_g and g_idx[diag_j] == s
        if diag_in_g:
            absL_aligned[diag_j] = diag_s
            sgn_aligned[diag_j] = 1
            in_L_support[diag_j] = True

        extra_idx_parts: list = []
        extra_abs_parts: list = []
        extra_sgn_parts: list = []
        if len(l_only_idx) > 0:
            extra_idx_parts.append(l_only_idx)
            extra_abs_parts.append(l_only_abs)
            extra_sgn_parts.append(l_only_sgn)
        if diag_s > 0 and not diag_in_g:
            extra_idx_parts.append(np.array([s], dtype=np.int32))
            extra_abs_parts.append(np.array([diag_s], dtype=np.float64))
            extra_sgn_parts.append(np.array([1], dtype=np.int8))
        if extra_idx_parts:
            extra_idx = np.concatenate(extra_idx_parts)
            extra_abs = np.concatenate(extra_abs_parts)
            extra_sgn = np.concatenate(extra_sgn_parts)
            n_extra = len(extra_idx)
            g_idx = np.concatenate([g_idx, extra_idx])
            g_dat = np.concatenate([g_dat, np.zeros(n_extra, dtype=np.float64)])
            absL_aligned = np.concatenate([absL_aligned, extra_abs])
            sgn_aligned = np.concatenate([sgn_aligned, extra_sgn])
            in_L_support = np.concatenate([in_L_support, np.ones(n_extra, dtype=bool)])
            n_g += n_extra



        G_restricted = g_dat * in_L_support
        Z_restricted = float(G_restricted.sum())


        if Z_restricted > 0.0:
            p_restricted = G_restricted / Z_restricted
        else:

            src_pos = np.where(g_idx == s)[0]
            if src_pos.size == 0:
                g_idx = np.concatenate([g_idx, np.array([s], dtype=np.int32)])
                g_dat = np.concatenate([g_dat, np.array([0.0], dtype=np.float64)])
                absL_aligned = np.concatenate(
                    [absL_aligned, np.array([diag_s], dtype=np.float64)]
                )
                sgn_aligned = np.concatenate(
                    [sgn_aligned, np.array([1], dtype=np.int8)]
                )
                in_L_support = np.concatenate(
                    [in_L_support, np.array([True], dtype=bool)]
                )
                G_restricted = np.concatenate(
                    [G_restricted, np.array([0.0], dtype=np.float64)]
                )
                src_pos = np.array([len(g_idx) - 1], dtype=np.int64)
                n_g += 1
            delta_s = np.zeros(n_g, dtype=np.float64)
            delta_s[int(src_pos[0])] = 1.0
            p_restricted = delta_s


        two_u = 0.5 * absL_aligned + 2.0 * rho_s * p_restricted


        q_full = two_u.copy()



        diag_mask = g_idx == s
        two_u[diag_mask] = 0.0

        total_mass = float(two_u.sum())
        if total_mass <= 0.0:
            return s, sigma, False, "deadend"
        two_u /= total_mass

        cumw_comb = np.cumsum(two_u)
        r = self.rng.random() * float(cumw_comb[-1])
        j = int(np.searchsorted(cumw_comb, r))
        j = min(max(j, 0), n_g - 1)

        s_new = int(g_idx[j])
        absL_is = float(absL_aligned[j])
        sgn = int(sgn_aligned[j])




        q_j = float(q_full[j])
        p_force = (
            (0.5 + absL_is / (4.0 * q_j)) if (absL_is > 0.0 and q_j > 0.0) else 0.5
        )


        if sgn == 0:
            sigma_new = 1 if self.rng.random() < 0.5 else -1
        else:
            forced_ori = int(-sgn * sigma)
            sigma_new = forced_ori if self.rng.random() < p_force else -forced_ori

        return s_new, sigma_new, True, "move"

    def _step_cached(self, k: int, s: int, sigma: int) -> Tuple[int, int, bool, str]:
        """
        Active transition kernel — exact paper construction.

        For k ≥ 1 uses Theorem 4 (P̂ = P̂₋ + P̂₊) implemented in _step_paper_walk.
        For k = 0 orientation is trivial; _step_paper_walk handles it via a separate branch.

        Legacy k=1 / k=2 explicit walk routines (_step_k1_legacy, _step_k2_legacy, etc.)
        are NOT used here.
        """
        if self.walk_type == "ordinary_unsigned":
            indptr, indices = self._ordinary_graphs[k]
            start, end = indptr[s:s + 2]
            if start == end:
                return s, 1, False, "deadend"
            # Match the existing node-walk laziness option; all launchers disable stays.
            if not self.k0_no_stay and self.rng.random() < 0.5:
                return s, 1, False, "stay"
            offset = min(int(self.rng.random() * (end - start)), int(end - start) - 1)
            return int(indices[start + offset]), 1, True, "move"
        return self._step_paper_walk(k, s, sigma)

    def _generate_single_sequence(
        self, strat_k: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        T = self.seq_len
        k = self._sample_k_for_sequence(strat_k=strat_k)
        s = self._sample_root_fixed_k(k)
        unsigned = k == 0 or self.walk_type == "ordinary_unsigned"
        sigma = 1 if unsigned else (1 if float(self.rng.random()) < 0.5 else -1)

        gids = np.empty((T,), dtype=np.int64)
        levels = np.empty((T,), dtype=np.int16)
        orients = np.empty((T,), dtype=np.int8)

        t = 0
        while t < T:
            gid = int(self.offs[k] + s)
            gids[t] = gid
            levels[t] = k
            orients[t] = sigma

            self.level_counts[k] += 1

            t += 1
            if t >= T:
                break


            if self.restart_prob > 0 and float(self.rng.random()) < self.restart_prob:
                gids[t] = self.reset_id
                levels[t] = -1
                orients[t] = 0
                self.trans_counts["reset"] += 1
                t += 1
                if t >= T:
                    break
                s = self._sample_root_fixed_k(k)
                sigma = 1 if unsigned else (1 if float(self.rng.random()) < 0.5 else -1)
                continue

            s_new, sigma_new, moved, action = self._step_cached(k, s, sigma)

            if action == "move":
                self.trans_counts["move"] += 1
                if k >= 1 and sigma_new != sigma:
                    self.trans_counts["flip"] += 1
                s, sigma = s_new, sigma_new
            elif action == "stay":
                pass
            elif action == "deadend":

                self.trans_counts["deadend"] += 1
                gids[t] = self.reset_id
                levels[t] = -1
                orients[t] = 0
                t += 1
                if t >= T:
                    break
                s = self._sample_root_fixed_k(k)
                sigma = 1 if unsigned else (1 if float(self.rng.random()) < 0.5 else -1)

        return gids, levels, orients

    def next_batch(self) -> Batch:
        T = self.seq_len
        B = max(1, self.batch_tokens // T)

        strat_levels = None
        if self.root_sampling == "stratified_level":
            ks = self._root_k_choices
            m = int(ks.size)
            if m > 0:


                B = max(m, ((B + m - 1) // m) * m)
                counts = np.round(self._root_k_probs * B).astype(int)
                counts[-1] = B - counts[:-1].sum()
                counts = np.maximum(counts, 1)
                B = int(counts.sum())
                strat_levels = np.repeat(ks, counts)
                self.rng.shuffle(strat_levels)

        gids_batch = np.empty((B, T), dtype=np.int64)
        levels_batch = np.empty((B, T), dtype=np.int16)
        orients_batch = np.empty((B, T), dtype=np.int8)

        if self.num_workers > 1 and B > 1:
            strat_list = [
                int(strat_levels[i]) if strat_levels is not None else None
                for i in range(B)
            ]
            seeds = self.rng.integers(0, np.iinfo(np.int32).max, size=B, dtype=np.int64)
            with ThreadPoolExecutor(max_workers=self.num_workers) as ex:
                outs = list(
                    ex.map(
                        lambda x: MultiKRandomWalkBatcher._seq_worker_generate(
                            self, x[0], int(x[1])
                        ),
                        zip(strat_list, seeds.tolist()),
                    )
                )
            for i, (gids, lv, ori, w_trans, w_levels) in enumerate(outs):
                gids_batch[i] = gids
                levels_batch[i] = lv
                orients_batch[i] = ori
                for k, v in w_trans.items():
                    self.trans_counts[k] += v
                self.level_counts += w_levels
        else:
            for i in range(B):
                sk = int(strat_levels[i]) if strat_levels is not None else None
                gids, lv, ori = self._generate_single_sequence(strat_k=sk)

                if T > 1:
                    stay_frac = float(np.mean(gids[1:] == gids[:-1]))
                    if stay_frac > self.max_stay_frac:
                        for _ in range(2):
                            gids, lv, ori = self._generate_single_sequence(strat_k=sk)
                            stay_frac = float(np.mean(gids[1:] == gids[:-1]))
                            if stay_frac <= self.max_stay_frac:
                                break

                gids_batch[i] = gids
                levels_batch[i] = lv
                orients_batch[i] = ori

        input_ids = torch.as_tensor(gids_batch, dtype=torch.long, device=self.device)
        levels_t = torch.as_tensor(levels_batch, dtype=torch.long, device=self.device)
        orients_t = torch.as_tensor(orients_batch, dtype=torch.long, device=self.device)

        return Batch(
            input_ids=input_ids,
            pos2simp=input_ids,
            levels=levels_t,
            orients=orients_t,
        )

    def gid_to_ks(self, gid: int) -> Tuple[int, int]:
        return gid_to_k_s(int(gid), self.offs)

    def candidate_neighbors_for_gid(
        self,
        gid: int,
        seq_gids=None,
        include_self: bool = True,
        max_out: Optional[int] = None,
        shuffle: bool = False,
    ) -> np.ndarray:
        """Return structural neighbor gids for a given simplex gid."""
        gid_i = int(gid)
        cached_full = self._neighbor_cache.get(gid_i, None)
        if cached_full is not None:
            result = cached_full.copy()
            if not include_self:
                result = result[result != gid_i]
            if shuffle and result.size > 1:
                self.rng.shuffle(result)
            if max_out is not None and result.size > int(max_out):
                result = result[: int(max_out)]
            return result

        k, s = gid_to_k_s(int(gid), self.offs)

        if k < 0 or k > self.kmax or s < 0 or s >= int(self.n_k[k]):
            return (
                np.array([int(gid)], dtype=np.int64)
                if include_self
                else np.empty((0,), dtype=np.int64)
            )

        out = {gid_i}

        faces, _ = self._faces_of_with_sign(k, s)
        if k >= 1:
            for f in faces:
                out.add(int(self.offs[k - 1] + int(f)))


        cofaces, _ = self._cofaces_of_with_sign(k, s)
        if (k + 1) < len(self.offs):
            for c in cofaces:
                out.add(int(self.offs[k + 1] + int(c)))


        if k > 0 and (k - 1) < len(self.D_up) and self.D_up[k - 1] is not None:
            D = self.D_up[k - 1]
            for f in faces:
                i0, i1 = D.indptr[int(f)], D.indptr[int(f) + 1]
                for idx in range(i0, i1):
                    out.add(int(self.offs[k] + int(D.indices[idx])))


        if k < len(self.D_down) and self.D_down[k] is not None:
            D = self.D_down[k]
            for c in cofaces:
                j0, j1 = D.indptr[int(c)], D.indptr[int(c) + 1]
                for jj in range(j0, j1):
                    out.add(int(self.offs[k] + int(D.indices[jj])))


        if self.D_top_extra_up is not None and k == self.kmax:
            D_up_e = self.D_top_extra_up
            if s < D_up_e.shape[0]:
                i0, i1 = D_up_e.indptr[s], D_up_e.indptr[s + 1]
                if self.D_top_extra_down is not None:
                    D_dn_e = self.D_top_extra_down
                    for idx in range(i0, i1):
                        c_extra = int(D_up_e.indices[idx])
                        j0, j1 = D_dn_e.indptr[c_extra], D_dn_e.indptr[c_extra + 1]
                        for jj in range(j0, j1):
                            out.add(int(self.offs[self.kmax] + int(D_dn_e.indices[jj])))

        result = np.array(sorted(out), dtype=np.int64)
        result = result[(result >= 0) & (result < self.Ntot)]

        if self._neighbor_cache_max > 0 and gid_i >= 0 and gid_i < self.Ntot:
            self._neighbor_cache[gid_i] = result.copy()
            self._neighbor_cache_order.append(gid_i)
            if len(self._neighbor_cache_order) > self._neighbor_cache_max:
                old = self._neighbor_cache_order.pop(0)
                if old in self._neighbor_cache:
                    del self._neighbor_cache[old]

        if not include_self:
            result = result[result != int(gid)]

        if shuffle and result.size > 1:
            self.rng.shuffle(result)

        if max_out is not None and result.size > int(max_out):
            result = result[: int(max_out)]

        return result

    def candidate_neighbors_for_gids(
        self,
        gids: np.ndarray,
        cap: int = 48,
        include_self: bool = False,
    ) -> np.ndarray:
        """Batch version: returns [len(gids), cap] matrix, padded with -1."""
        gids = np.asarray(gids, dtype=np.int64)
        U = gids.size
        out = np.full((U, cap), -1, dtype=np.int64)
        if U == 0:
            return out

        uniq, inv = np.unique(gids, return_inverse=True)
        packed = {}
        for u in uniq.tolist():
            nbrs = self.candidate_neighbors_for_gid(
                int(u),
                include_self=include_self,
            )
            if nbrs.size == 0:
                packed[int(u)] = None
                continue
            if nbrs.size > int(cap):
                nbrs = self.rng.choice(nbrs, size=int(cap), replace=False)
            packed[int(u)] = nbrs

        for i in range(U):
            arr = packed.get(int(uniq[inv[i]]), None)
            if arr is None:
                continue
            out[i, : arr.size] = arr
        return out

    def _build_stats_dict(self) -> Dict:
        total_level = max(1, int(self.level_counts.sum()))
        level_share = [
            float(self.level_counts[k]) / total_level for k in range(self.kmax + 1)
        ]

        return {
            "trans": dict(self.trans_counts),
            "level_share": level_share,
        }

    def pop_stats(self) -> Dict:
        """Return stats and reset counters."""
        s = self._build_stats_dict()
        self.trans_counts = dict(move=0, reset=0, flip=0, deadend=0)
        self.level_counts[:] = 0
        return s

    def peek_stats(self) -> Dict:
        """Return stats without resetting counters."""
        return self._build_stats_dict()
