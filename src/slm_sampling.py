"""
Sampling and completion helpers for SLM objectives.

Builds autoregressive batches, level-aware masks, candidate sets, and
completion metrics used during training and evaluation.
"""
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field
import numpy as np
import os
import time
import torch
import inspect
import torch.nn.functional as F
import zlib
from src.slm_utils import (
    _unwrap,
    _check_idx,
    nucleus_,
    _build_sampling_candidates,
    safe_index_select_0,
    levels_from_ids_t,
    _sanitize_cand_np,
)
import warnings


@dataclass
class CompletionMetrics:
    top1_acc_in: float = float("nan")
    top1_acc_all: float = float("nan")
    top3_acc_in: float = float("nan")
    top3_acc_all: float = float("nan")
    top5_acc_in: float = float("nan")
    top5_acc_all: float = float("nan")
    coverage: float = float("nan")
    cand_mean: float = float("nan")
    cand_median: float = float("nan")
    n_total: int = 0
    n_covered: int = 0

    top1_ok: int = 0
    top3_ok: int = 0
    top5_ok: int = 0
    cand_sizes_raw: List[int] = field(default_factory=list)

    per_level_top1_acc: Dict[int, float] = field(default_factory=dict)
    per_level_top3_acc: Dict[int, float] = field(default_factory=dict)
    per_level_top5_acc: Dict[int, float] = field(default_factory=dict)
    per_level_coverage: Dict[int, float] = field(default_factory=dict)
    per_level_n_total: Dict[int, int] = field(default_factory=dict)
    per_level_n_covered: Dict[int, int] = field(default_factory=dict)
    per_level_cand_mean: Dict[int, float] = field(default_factory=dict)

    per_level_top1_ok: Dict[int, int] = field(default_factory=dict)
    per_level_top3_ok: Dict[int, int] = field(default_factory=dict)
    per_level_top5_ok: Dict[int, int] = field(default_factory=dict)
    per_level_cand_sizes_raw: Dict[int, List[int]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "top1_acc_in": self.top1_acc_in,
            "top1_acc_all": self.top1_acc_all,
            "top3_acc_in": self.top3_acc_in,
            "top3_acc_all": self.top3_acc_all,
            "top5_acc_in": self.top5_acc_in,
            "top5_acc_all": self.top5_acc_all,
            "coverage": self.coverage,
            "cand_mean": self.cand_mean,
            "cand_median": self.cand_median,
            "n_total": self.n_total,
            "n_covered": self.n_covered,
        }
        for k in sorted(self.per_level_top1_acc.keys()):
            d[f"k{k}_top1_acc"] = self.per_level_top1_acc.get(k, float("nan"))
            d[f"k{k}_top3_acc"] = self.per_level_top3_acc.get(k, float("nan"))
            d[f"k{k}_top5_acc"] = self.per_level_top5_acc.get(k, float("nan"))
            d[f"k{k}_cov"] = self.per_level_coverage.get(k, float("nan"))
            d[f"k{k}_n"] = self.per_level_n_covered.get(k, 0)
        return d

    @staticmethod
    def aggregate(metrics_list: List["CompletionMetrics"]) -> "CompletionMetrics":
        if not metrics_list:
            return CompletionMetrics()

        total_top1_ok = 0
        total_top3_ok = 0
        total_top5_ok = 0
        total_covered = 0
        total_n = 0
        all_cand_sizes: List[int] = []

        level_top1_ok: Dict[int, int] = {}
        level_top3_ok: Dict[int, int] = {}
        level_top5_ok: Dict[int, int] = {}
        level_covered: Dict[int, int] = {}
        level_total: Dict[int, int] = {}
        level_cand_sizes: Dict[int, List[int]] = {}

        def _sum_ok(
            ok: int, acc: float, n_cov: int, *, prefer_count: bool = True
        ) -> int:
            if n_cov <= 0:
                return 0
            if prefer_count and (0 <= int(ok) <= int(n_cov)):
                return int(ok)
            if np.isfinite(acc):
                return int(round(float(acc) * int(n_cov)))
            if 0 <= int(ok) <= int(n_cov):
                return int(ok)
            return 0

        for m in metrics_list:
            total_covered += m.n_covered
            total_n += m.n_total

            rate_only_global = (
                m.n_covered > 0
                and m.top1_ok == 0
                and m.top3_ok == 0
                and m.top5_ok == 0
                and (
                    (np.isfinite(m.top1_acc_in) and m.top1_acc_in > 0.0)
                    or (np.isfinite(m.top3_acc_in) and m.top3_acc_in > 0.0)
                    or (np.isfinite(m.top5_acc_in) and m.top5_acc_in > 0.0)
                )
            )
            if rate_only_global:
                total_top1_ok += _sum_ok(
                    m.top1_ok, m.top1_acc_in, m.n_covered, prefer_count=False
                )
                total_top3_ok += _sum_ok(
                    m.top3_ok, m.top3_acc_in, m.n_covered, prefer_count=False
                )
                total_top5_ok += _sum_ok(
                    m.top5_ok, m.top5_acc_in, m.n_covered, prefer_count=False
                )
            else:
                total_top1_ok += int(m.top1_ok)
                total_top3_ok += int(m.top3_ok)
                total_top5_ok += int(m.top5_ok)

            if m.cand_sizes_raw:
                all_cand_sizes.extend(m.cand_sizes_raw)

            for k in set(m.per_level_n_covered.keys()) | set(
                m.per_level_n_total.keys()
            ):
                nc = m.per_level_n_covered.get(k, 0)
                nt = m.per_level_n_total.get(k, 0)
                level_covered[k] = level_covered.get(k, 0) + nc
                level_total[k] = level_total.get(k, 0) + nt

                k_top1_ok = int(m.per_level_top1_ok.get(k, 0))
                k_top3_ok = int(m.per_level_top3_ok.get(k, 0))
                k_top5_ok = int(m.per_level_top5_ok.get(k, 0))
                k_top1_acc = float(m.per_level_top1_acc.get(k, float("nan")))
                k_top3_acc = float(m.per_level_top3_acc.get(k, float("nan")))
                k_top5_acc = float(m.per_level_top5_acc.get(k, float("nan")))
                rate_only_level = (
                    nc > 0
                    and k_top1_ok == 0
                    and k_top3_ok == 0
                    and k_top5_ok == 0
                    and (
                        (np.isfinite(k_top1_acc) and k_top1_acc > 0.0)
                        or (np.isfinite(k_top3_acc) and k_top3_acc > 0.0)
                        or (np.isfinite(k_top5_acc) and k_top5_acc > 0.0)
                    )
                )
                if rate_only_level:
                    level_top1_ok[k] = level_top1_ok.get(k, 0) + _sum_ok(
                        k_top1_ok, k_top1_acc, nc, prefer_count=False
                    )
                    level_top3_ok[k] = level_top3_ok.get(k, 0) + _sum_ok(
                        k_top3_ok, k_top3_acc, nc, prefer_count=False
                    )
                    level_top5_ok[k] = level_top5_ok.get(k, 0) + _sum_ok(
                        k_top5_ok, k_top5_acc, nc, prefer_count=False
                    )
                else:
                    level_top1_ok[k] = level_top1_ok.get(k, 0) + k_top1_ok
                    level_top3_ok[k] = level_top3_ok.get(k, 0) + k_top3_ok
                    level_top5_ok[k] = level_top5_ok.get(k, 0) + k_top5_ok

                if k in m.per_level_cand_sizes_raw and m.per_level_cand_sizes_raw[k]:
                    if k not in level_cand_sizes:
                        level_cand_sizes[k] = []
                    level_cand_sizes[k].extend(m.per_level_cand_sizes_raw[k])

        result = CompletionMetrics()
        result.n_total = total_n
        result.n_covered = total_covered
        result.top1_ok = total_top1_ok
        result.top3_ok = total_top3_ok
        result.top5_ok = total_top5_ok
        result.cand_sizes_raw = all_cand_sizes

        result.coverage = total_covered / max(1, total_n)
        result.top1_acc_in = total_top1_ok / max(1, total_covered)
        result.top1_acc_all = total_top1_ok / max(1, total_n)
        result.top3_acc_in = total_top3_ok / max(1, total_covered)
        result.top3_acc_all = total_top3_ok / max(1, total_n)
        result.top5_acc_in = total_top5_ok / max(1, total_covered)
        result.top5_acc_all = total_top5_ok / max(1, total_n)

        if all_cand_sizes:
            result.cand_mean = sum(all_cand_sizes) / len(all_cand_sizes)
            result.cand_median = float(np.median(all_cand_sizes))

        for k in sorted(set(level_covered.keys()) | set(level_total.keys())):
            nc = level_covered.get(k, 0)
            nt = level_total.get(k, 0)
            result.per_level_n_covered[k] = nc
            result.per_level_n_total[k] = nt
            result.per_level_top1_ok[k] = level_top1_ok.get(k, 0)
            result.per_level_top3_ok[k] = level_top3_ok.get(k, 0)
            result.per_level_top5_ok[k] = level_top5_ok.get(k, 0)
            result.per_level_coverage[k] = nc / max(1, nt)
            result.per_level_top1_acc[k] = level_top1_ok.get(k, 0) / max(1, nc)
            result.per_level_top3_acc[k] = level_top3_ok.get(k, 0) / max(1, nc)
            result.per_level_top5_acc[k] = level_top5_ok.get(k, 0) / max(1, nc)
            if k in level_cand_sizes and level_cand_sizes[k]:
                result.per_level_cand_mean[k] = sum(level_cand_sizes[k]) / len(
                    level_cand_sizes[k]
                )
                result.per_level_cand_sizes_raw[k] = level_cand_sizes[k]

        return result


warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")


def nucleus_batched_(
    probs: torch.Tensor, top_p: float, *, warn_bad: bool = True
) -> torch.Tensor:
    top_p = float(max(1e-6, min(1.0, top_p)))
    if top_p >= 1.0:
        return probs

    sp, idx = probs.float().clamp_min_(0).sort(dim=-1, descending=True)
    cdf = sp.cumsum(dim=-1)
    cut = cdf > top_p
    cut[..., 0] = False
    sp[cut] = 0

    mass = sp.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    bad = ~torch.isfinite(mass) | (mass <= 0)

    if bad.any():
        cnt = int(bad.sum().item())
        nucleus_batched_._bad_total = (
            int(getattr(nucleus_batched_, "_bad_total", 0)) + cnt
        )

        if warn_bad:
            bad_idx = torch.nonzero(bad.squeeze(-1), as_tuple=False).squeeze(1).tolist()
            warnings.warn(
                f"nucleus_batched_: repaired {cnt}/{probs.size(0)} bad rows "
                f"(total repaired so far={nucleus_batched_._bad_total}). "
                f"bad batch indices={bad_idx[:16]}{'...' if len(bad_idx)>16 else ''}"
            )

        sp[bad.squeeze(-1)] = 0
        sp[bad.squeeze(-1), 0] = 1.0
        mass[bad] = 1.0

    probs.zero_()
    probs.scatter_(dim=-1, index=idx, src=sp.to(dtype=probs.dtype))
    probs.div_(mass.to(dtype=probs.dtype))
    return probs


def argmax_first(logits: torch.Tensor) -> int:
    """Return argmax index; ties broken by first occurrence (lowest position)."""
    if logits.numel() == 0:
        return 0
    if not torch.isfinite(logits).all():
        logits = torch.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)
    return int(torch.argmax(logits).item())


@torch.no_grad()
def level_for_id(id_scalar: int, offs_starts_t: torch.Tensor) -> int:

    if offs_starts_t.numel() <= 1:
        return 0
    x = torch.tensor([int(id_scalar)], device=offs_starts_t.device, dtype=torch.long)
    k = int(torch.searchsorted(offs_starts_t, x, right=True).item()) - 1
    kmax = int(offs_starts_t.numel()) - 1
    if k < 0:
        return 0
    if k > kmax:
        return kmax
    return k


def split_ids_by_level(input_ids: torch.Tensor, levels: torch.Tensor, k_bounds):
    ids_per_k = {}
    for k, (lo, hi) in enumerate(k_bounds):
        m = levels == k
        if m.any():
            local = input_ids[m] - lo
            _check_idx(f"level_{k}", local, hi - lo)
            ids_per_k[k] = local.unique()
    return ids_per_k


def generate_completion(
    core,
    head,
    batcher,
    offs_all,
    init_seq_gids: np.ndarray,
    max_steps: int = 10,
    device=None,
    offs_starts_t: Optional[torch.Tensor] = None,
    avoid_revisit: bool = True,
    reset_id: Optional[int] = None,
):
    if device is None:
        device = next(core.parameters()).device
    core = _unwrap(core)

    if offs_starts_t is None:
        offs_starts_t = torch.tensor(offs_all[:-1], device=device, dtype=torch.long)
    else:
        if offs_starts_t.device != device:
            offs_starts_t = offs_starts_t.to(device=device)
        if offs_starts_t.dtype != torch.long:
            offs_starts_t = offs_starts_t.to(dtype=torch.long)

    V_head = int(head.weight.size(0))

    tok_emb = getattr(core.bridge, "tok", None)
    V_emb = int(tok_emb.num_embeddings) if tok_emb is not None else None
    V_graph = int(offs_all[-1])

    if V_emb is None:
        V_emb = V_head

    if V_head != V_emb:
        raise RuntimeError(f"V mismatch: head={V_head} vs emb={V_emb}")

    if (V_emb != V_graph) and (V_emb != V_graph + 1):
        raise RuntimeError(
            f"V mismatch: offs_all[-1]={V_graph} vs emb={V_emb} (expected equal or +1)"
        )

    seq = init_seq_gids.astype(np.int64).tolist()
    if len(seq) == 0:
        return np.array([], dtype=np.int64)

    seq_np = np.asarray(seq, dtype=np.int64)
    if int(seq_np.min()) < 0 or int(seq_np.max()) >= V_graph:
        raise RuntimeError(
            f"init_seq_gids OOV for graph: min={int(seq_np.min())} max={int(seq_np.max())} V_graph={V_graph}"
        )

    recent_window = 4 if avoid_revisit else 0

    supports_root_k_override = False
    try:
        params = inspect.signature(batcher.candidate_neighbors_for_gid).parameters
        supports_root_k_override = "root_k_override" in params
    except Exception:
        supports_root_k_override = False

    for _ in range(max_steps):
        gid_ctx = int(seq[-1])

        cand_kwargs = {"include_self": (not avoid_revisit)}
        if supports_root_k_override and hasattr(batcher, "kmax"):
            cand_kwargs["root_k_override"] = batcher.kmax
        cand_raw = batcher.candidate_neighbors_for_gid(gid_ctx, None, **cand_kwargs)
        if cand_raw is None:
            dead_end = True
            cand = None
            cand_pre = None
        else:
            cand_pre = np.asarray(cand_raw, dtype=np.int64)
            cand_pre = cand_pre[(cand_pre >= 0) & (cand_pre < V_graph)]
            cand = cand_pre
            dead_end = cand.size == 0

        if (not dead_end) and avoid_revisit:
            cand = cand[cand != gid_ctx]
            dead_end = cand.size == 0

        if dead_end:

            if (
                len(seq) > 1
                and recent_window > 0
                and (cand_pre is not None)
                and (cand_pre.size > 0)
            ):
                recent = set(seq[-recent_window:])
                cand_filtered = np.array(
                    [c for c in cand_pre if c not in recent], dtype=np.int64
                )
                if cand_filtered.size > 0:
                    cand = cand_filtered
                    dead_end = False
            if dead_end and reset_id is not None:
                seq.append(int(reset_id))
                break
            if dead_end:
                break

        max_pos = None
        if (
            getattr(core.bridge, "use_pos", False)
            and hasattr(core.bridge, "pos")
            and (core.bridge.pos is not None)
        ):
            max_pos = int(core.bridge.pos.num_embeddings)
        seq_model = seq if (max_pos is None or len(seq) <= max_pos) else seq[-max_pos:]

        ids_t = torch.tensor([seq_model], device=device, dtype=torch.long)
        lv_t = levels_from_ids_t(ids_t[0], offs_starts_t).unsqueeze(0)

        mn = int(ids_t.min().item())
        mx = int(ids_t.max().item())
        if mn < 0 or mx >= V_graph:
            raise RuntimeError(
                f"ids_t OOV for graph: min={mn} max={mx} V_graph={V_graph}"
            )

        with torch.no_grad():
            z = core.bridge.forward_inputs(
                ids_t, levels=lv_t, orients=None, tok_emb_override=None
            )
            h = core.decoder(z)
            H_last = h[:, -1, :]

            idx_t = torch.from_numpy(cand).to(device=device, dtype=torch.long)

            W_sub = safe_index_select_0(head.weight, idx_t, name="gen/W").to(
                torch.float32
            )
            b_sub = (
                safe_index_select_0(head.bias, idx_t, name="gen/b").to(torch.float32)
                if head.bias is not None
                else None
            )
            scores = F.linear(H_last.to(torch.float32), W_sub, b_sub).squeeze(0)

            j = argmax_first(scores)
            gid_next = int(cand[j])

            if gid_next < 0 or gid_next >= V_graph:
                raise RuntimeError(
                    f"gid_next OOV for graph: {gid_next} V_graph={V_graph}"
                )

        seq.append(gid_next)

    return np.array(seq, dtype=np.int64)


@torch.no_grad()
def completion_top1_acc_last_step(
    core, head, batch, batcher, device, max_scan: int = 32
):
    try:
        x = batch.input_ids
        levels = batch.levels
        B, T_full = x.shape
        if T_full < 2:
            return float("nan"), float("nan"), float("nan"), float("nan"), float("nan")

        x_np = x.detach().cpu().numpy().astype(np.int64)

        V_gid = int(batcher.Ntot)
        W0 = head.weight
        b0 = head.bias

        ok = 0
        covered = 0
        total = B
        cand_sizes = []
        cache = {}
        cache_max = (
            int(getattr(getattr(core, "args", None), "completion_cache_max", 256))
            if hasattr(core, "args")
            else 256
        )
        max_pos = None
        if (
            getattr(core.bridge, "use_pos", False)
            and hasattr(core.bridge, "pos")
            and core.bridge.pos is not None
        ):
            max_pos = int(core.bridge.pos.num_embeddings)
        for bi in range(B):
            seq = x_np[bi]
            chosen_t = None
            chosen_ctx = None
            chosen_truth = None
            chosen_cand = None
            for dt in range(min(max_scan, T_full - 1)):
                t = T_full - 1 - dt
                if t <= 0:
                    break

                gid_ctx = int(seq[t - 1])
                truth = int(seq[t])
                if truth == gid_ctx:
                    continue

                cand = batcher.candidate_neighbors_for_gid(
                    gid_ctx, None, include_self=True
                )
                cand = _sanitize_cand_np(cand, V_gid)
                if cand.size == 0:
                    continue
                if truth < 0 or truth >= V_gid:
                    continue
                if not bool(np.any(cand == truth)):
                    continue

                chosen_t = t
                chosen_ctx = gid_ctx
                chosen_truth = truth
                chosen_cand = cand
                break

            if chosen_t is None:
                continue

            cand = chosen_cand
            if cand is None:
                cand = batcher.candidate_neighbors_for_gid(
                    chosen_ctx, None, include_self=True
                )
                cand = _sanitize_cand_np(cand, V_gid)
            if cand.size == 0:
                continue

            if cand.size and (cand.max() >= V_gid or cand.min() < 0):
                raise RuntimeError(
                    f"cand OOV: min={cand.min()} max={cand.max()} V_gid={V_gid}"
                )

            T_seq = int(len(seq))
            start = 0
            if (max_pos is not None) and (T_seq > max_pos):
                start = T_seq - max_pos

            if (chosen_t - 1) < start:
                continue
            covered += 1
            cand_sizes.append(int(chosen_cand.size) if chosen_cand is not None else 0)
            seq_tail = seq[start:]
            lv_tail = levels[bi, start:].detach()
            ori_tail = (
                batch.orients[bi, start:].detach()
                if hasattr(batch, "orients") and batch.orients is not None
                else None
            )

            chosen_t_rel = chosen_t - start
            ids_t = torch.tensor(seq_tail[None, :], device=device, dtype=torch.long)
            lv_t = lv_tail[None, :].to(device=device, dtype=levels.dtype)
            ori_t = (
                ori_tail[None, :].to(device=device) if ori_tail is not None else None
            )

            z = core.bridge.forward_inputs(ids_t, levels=lv_t, orients=ori_t)
            h_seq = core.decoder(z)

            H_ctx = h_seq[:, chosen_t_rel - 1, :]

            idx_t = torch.tensor(cand, device=device, dtype=torch.long)

            cand_bytes = np.asarray(cand, dtype=np.int32).tobytes()
            cand_hash = zlib.crc32(cand_bytes)
            key = (
                int(chosen_ctx),
                int(cand_hash),
                int(len(cand)),
                int(cand[0]),
                int(cand[-1]),
                int(cand.sum()),
            )
            cached = cache.get(key, None)
            if cached is None:
                W_sub = safe_index_select_0(W0, idx_t, name="completion/W0").to(
                    torch.float32
                )
                b_sub = (
                    safe_index_select_0(b0, idx_t, name="completion/b0").to(
                        torch.float32
                    )
                    if b0 is not None
                    else None
                )
                if len(cache) >= cache_max:
                    cache.pop(next(iter(cache)))
                cache[key] = (W_sub, b_sub)
            else:
                W_sub, b_sub = cached
            scores = F.linear(H_ctx.to(torch.float32), W_sub, b_sub).squeeze(0)

            j = argmax_first(scores)
            pred_gid = int(cand[j])
            ok += int(pred_gid == chosen_truth)

        acc_in = ok / max(1, covered)
        acc_all = ok / max(1, total)
        cov = covered / max(1, total)
        if cand_sizes:
            cand_mean = sum(cand_sizes) / len(cand_sizes)
            cand_median = float(np.median(cand_sizes))
        else:
            cand_mean = float("nan")
            cand_median = float("nan")
        return acc_in, acc_all, cov, cand_mean, cand_median
    except Exception as e:
        completion_top1_acc_last_step._fail_total = (
            int(getattr(completion_top1_acc_last_step, "_fail_total", 0)) + 1
        )
        n = int(completion_top1_acc_last_step._fail_total)
        if n <= 5:
            warnings.warn(
                f"completion_top1_acc_last_step failed ({n}): {type(e).__name__}: {e}"
            )
        dbg = bool(getattr(getattr(core, "args", None), "debug_completion_acc", False))
        if dbg:
            raise
        return float("nan"), float("nan"), float("nan"), float("nan"), float("nan")


@torch.no_grad()
def completion_metrics_extended(
    core,
    head,
    batch,
    batcher,
    device,
    max_scan: int = 32,
    split_mod: int = 1,
    split_idx: int = 0,
    split_mode: str = "all",
    split_unit: str = "sequence",
    sample_div: int = 50,
    sample_mod: int = 2,
    level_ranges: Optional[List[Tuple[int, int]]] = None,
) -> CompletionMetrics:
    result = CompletionMetrics()

    try:
        x = batch.input_ids
        levels = batch.levels
        B, T_full = x.shape
        if T_full < 2:
            return result

        x_np = x.detach().cpu().numpy().astype(np.int64)
        levels_np = levels.detach().cpu().numpy().astype(np.int64)

        V_gid = int(batcher.Ntot)
        W0 = head.weight
        b0 = head.bias

        split_mod = int(max(1, int(split_mod)))
        split_idx = int(split_idx)
        split_mode = str(split_mode).strip().lower()
        if split_mode not in ("all", "val", "train"):
            split_mode = "all"
        split_unit = str(split_unit).strip().lower()
        if split_unit not in ("target", "sequence"):
            split_unit = "sequence"
        if split_mod > 1:
            split_idx = max(0, min(split_idx, split_mod - 1))
        sample_div = int(max(1, int(sample_div)))
        sample_mod = int(max(1, int(sample_mod)))

        def _gid_in_val_split(gid: int) -> bool:

            h = (int(gid) * 1103515245 + 12345) & 0x7FFFFFFF
            return int(h % split_mod) == split_idx

        def _seq_split_id(seq_row: np.ndarray) -> int:

            if seq_row is None or int(seq_row.size) == 0:
                return 0
            m = int(min(16, int(seq_row.size)))
            h = 2166136261
            for j in range(m):
                tok = int(seq_row[j])
                if tok < 0:
                    tok = 0
                h = (h ^ (tok + 1)) & 0x7FFFFFFF
                h = (h * 16777619) & 0x7FFFFFFF
            return int(h)

        top1_ok = 0
        top3_ok = 0
        top5_ok = 0
        covered = 0
        total = 0
        cand_sizes = []

        level_top1_ok: Dict[int, int] = {}
        level_top3_ok: Dict[int, int] = {}
        level_top5_ok: Dict[int, int] = {}
        level_covered: Dict[int, int] = {}
        level_total: Dict[int, int] = {}
        level_cand_sizes: Dict[int, List[int]] = {}

        cache = {}
        cache_max = 256

        max_pos = None
        if (
            getattr(core.bridge, "use_pos", False)
            and hasattr(core.bridge, "pos")
            and core.bridge.pos is not None
        ):
            max_pos = int(core.bridge.pos.num_embeddings)

        def _pos_hash(bi: int, t: int, gid_ctx: int, truth: int) -> int:
            h = (
                (int(t) * 73856093)
                ^ (int(gid_ctx) * 19349663)
                ^ (int(truth) * 83492791)
                ^ (int(bi) * 2654435761)
            ) & 0x7FFFFFFF
            return int(h)

        for bi in range(B):
            seq = x_np[bi]
            seq_levels = levels_np[bi]
            T_seq = int(len(seq))
            start = 0
            if (max_pos is not None) and (T_seq > max_pos):
                start = T_seq - max_pos
            t_lo = max(start + 1, T_full - int(max_scan))

            eval_pos = []
            for t in range(t_lo, T_full):
                if t <= 0:
                    continue
                gid_ctx = int(seq[t - 1])
                truth = int(seq[t])
                truth_level = int(seq_levels[t])
                if (
                    gid_ctx < 0
                    or gid_ctx >= batcher.Ntot
                    or truth < 0
                    or truth >= batcher.Ntot
                ):
                    continue
                if truth == gid_ctx:
                    continue
                if split_mod > 1 and split_mode != "all":
                    sid = _seq_split_id(seq) if split_unit == "sequence" else int(truth)
                    in_val = _gid_in_val_split(sid)
                    if (split_mode == "val" and (not in_val)) or (
                        split_mode == "train" and in_val
                    ):
                        continue
                eval_pos.append((t, gid_ctx, truth, truth_level))

            if not eval_pos:
                continue

            picked = []
            for (t, gid_ctx, truth, truth_level) in eval_pos:
                h = _pos_hash(bi, t, gid_ctx, truth)
                if (h % sample_mod) == 0:
                    picked.append((h, t, gid_ctx, truth, truth_level))
            used_empty_fallback = False
            if not picked:
                used_empty_fallback = True
                mid_i = int(len(eval_pos) // 2)
                last_i = int(len(eval_pos) - 1)
                for i in sorted(set([mid_i, last_i])):
                    t, gid_ctx, truth, truth_level = eval_pos[i]
                    h = _pos_hash(bi, t, gid_ctx, truth)
                    picked.append((h, t, gid_ctx, truth, truth_level))
                completion_metrics_extended._empty_sample_warn_total = (
                    int(
                        getattr(
                            completion_metrics_extended, "_empty_sample_warn_total", 0
                        )
                    )
                    + 1
                )
                n_warn = int(completion_metrics_extended._empty_sample_warn_total)
                if n_warn <= 5:
                    warnings.warn(
                        "completion sampling selected no positions; fallback to mid+last positions."
                    )
            picked.sort(key=lambda z: z[0])
            budget = max(1, len(eval_pos) // sample_div)
            if not used_empty_fallback:
                picked = picked[:budget]

            seq_tail = seq[start:]
            lv_tail = levels[bi, start:].detach()
            ori_tail = (
                batch.orients[bi, start:].detach()
                if hasattr(batch, "orients") and batch.orients is not None
                else None
            )
            ids_t = torch.tensor(seq_tail[None, :], device=device, dtype=torch.long)
            lv_t = lv_tail[None, :].to(device=device, dtype=levels.dtype)
            ori_t = (
                ori_tail[None, :].to(device=device) if ori_tail is not None else None
            )
            z = core.bridge.forward_inputs(ids_t, levels=lv_t, orients=ori_t)
            h_seq = core.decoder(z)

            for (_h, t, gid_ctx, truth, truth_level) in picked:
                chosen_level = int(truth_level)
                total += 1
                level_total[chosen_level] = level_total.get(chosen_level, 0) + 1

                if truth < 0 or truth >= V_gid:
                    continue
                if level_ranges is not None:









                    _FULL_LEVEL_CAND_CAP = int(
                        os.environ.get("SLM_COMPL_FULL_CAP", "50000")
                    )
                    if chosen_level < 0 or chosen_level >= len(level_ranges):
                        continue
                    lo, hi = level_ranges[chosen_level]
                    level_size = max(0, min(hi, V_gid) - max(lo, 0))
                    if level_size <= _FULL_LEVEL_CAND_CAP:

                        cand = np.arange(max(lo, 0), min(hi, V_gid), dtype=np.int64)
                    else:

                        cand = batcher.candidate_neighbors_for_gid(
                            gid_ctx,
                            None,
                            include_self=True,
                        )
                        cand = _sanitize_cand_np(cand, V_gid)
                        if cand.size == 0:
                            continue
                        if not bool(np.any(cand == truth)):
                            continue
                else:
                    cand = batcher.candidate_neighbors_for_gid(
                        gid_ctx,
                        None,
                        include_self=True,
                    )
                    cand = _sanitize_cand_np(cand, V_gid)
                    if cand.size == 0:
                        continue
                    if not bool(np.any(cand == truth)):
                        continue

                chosen_t_rel = int(t - start)
                if chosen_t_rel <= 0:
                    continue
                H_ctx = h_seq[:, chosen_t_rel - 1, :]

                covered += 1
                level_covered[chosen_level] = level_covered.get(chosen_level, 0) + 1
                cand_sizes.append(int(cand.size))
                if chosen_level not in level_cand_sizes:
                    level_cand_sizes[chosen_level] = []
                level_cand_sizes[chosen_level].append(int(cand.size))

                idx_t = torch.tensor(cand, device=device, dtype=torch.long)

                cand_bytes = np.asarray(cand, dtype=np.int32).tobytes()
                cand_hash = zlib.crc32(cand_bytes)
                key = (
                    int(gid_ctx),
                    int(cand_hash),
                    int(len(cand)),
                    int(cand[0]),
                    int(cand[-1]),
                    int(cand.sum()),
                )
                cached = cache.get(key, None)
                if cached is None:
                    W_sub = safe_index_select_0(W0, idx_t, name="completion/W0").to(
                        torch.float32
                    )
                    b_sub = (
                        safe_index_select_0(b0, idx_t, name="completion/b0").to(
                            torch.float32
                        )
                        if b0 is not None
                        else None
                    )
                    if len(cache) >= cache_max:
                        cache.pop(next(iter(cache)))
                    cache[key] = (W_sub, b_sub)
                else:
                    W_sub, b_sub = cached
                scores = F.linear(H_ctx.to(torch.float32), W_sub, b_sub).squeeze(0)

                n_cand = scores.numel()
                k_vals = [1, min(3, n_cand), min(5, n_cand)]

                sorted_indices = torch.argsort(scores, descending=True)
                pred_gids = cand[sorted_indices.cpu().numpy()]

                if pred_gids[0] == truth:
                    top1_ok += 1
                    level_top1_ok[chosen_level] = level_top1_ok.get(chosen_level, 0) + 1

                if truth in pred_gids[: k_vals[1]]:
                    top3_ok += 1
                    level_top3_ok[chosen_level] = level_top3_ok.get(chosen_level, 0) + 1

                if truth in pred_gids[: k_vals[2]]:
                    top5_ok += 1
                    level_top5_ok[chosen_level] = level_top5_ok.get(chosen_level, 0) + 1

        result.n_total = total
        result.n_covered = covered
        result.top1_ok = top1_ok
        result.top3_ok = top3_ok
        result.top5_ok = top5_ok
        result.cand_sizes_raw = list(cand_sizes)

        result.coverage = covered / max(1, total)
        result.top1_acc_in = top1_ok / max(1, covered)
        result.top1_acc_all = top1_ok / max(1, total)
        result.top3_acc_in = top3_ok / max(1, covered)
        result.top3_acc_all = top3_ok / max(1, total)
        result.top5_acc_in = top5_ok / max(1, covered)
        result.top5_acc_all = top5_ok / max(1, total)

        if cand_sizes:
            result.cand_mean = sum(cand_sizes) / len(cand_sizes)
            result.cand_median = float(np.median(cand_sizes))

        for k in sorted(set(level_total.keys()) | set(level_covered.keys())):
            nc = level_covered.get(k, 0)
            nt = level_total.get(k, 0)
            result.per_level_n_total[k] = nt
            result.per_level_n_covered[k] = nc
            result.per_level_top1_ok[k] = level_top1_ok.get(k, 0)
            result.per_level_top3_ok[k] = level_top3_ok.get(k, 0)
            result.per_level_top5_ok[k] = level_top5_ok.get(k, 0)
            result.per_level_coverage[k] = nc / max(1, nt)
            result.per_level_top1_acc[k] = level_top1_ok.get(k, 0) / max(1, nc)
            result.per_level_top3_acc[k] = level_top3_ok.get(k, 0) / max(1, nc)
            result.per_level_top5_acc[k] = level_top5_ok.get(k, 0) / max(1, nc)
            if k in level_cand_sizes and level_cand_sizes[k]:
                result.per_level_cand_mean[k] = sum(level_cand_sizes[k]) / len(
                    level_cand_sizes[k]
                )
                result.per_level_cand_sizes_raw[k] = list(level_cand_sizes[k])

        return result

    except Exception as e:
        completion_metrics_extended._fail_total = (
            int(getattr(completion_metrics_extended, "_fail_total", 0)) + 1
        )
        n = int(completion_metrics_extended._fail_total)
        if n <= 5:
            warnings.warn(
                f"completion_metrics_extended failed ({n}): {type(e).__name__}: {e}"
            )
        dbg = bool(getattr(getattr(core, "args", None), "debug_completion_acc", False))
        if dbg:
            raise
        return result


def build_sampling_candidates_1d(
    *,
    core,
    ctx_id: torch.Tensor,
    h_last: torch.Tensor,
    offs_starts_t: torch.Tensor,
    n_k_t: torch.Tensor,
    mask_id: int | None,
    rand_k: int = 256,
    same_level_k: int = 256,
    max_cands: int = 2048,
    debug: bool = False,
) -> torch.Tensor:
    cand2d = _build_sampling_candidates(
        y=ctx_id.to(torch.long),
        ctx=ctx_id.to(torch.long),
        core=core,
        batcher=None,
        topo_cap=0,
        rand_k=int(rand_k),
        max_cands=int(max_cands),
        offs_starts_t=offs_starts_t,
        n_k_t=n_k_t,
        same_level_k=int(same_level_k),
        forbid_id=mask_id,
    )

    if cand2d.dim() != 2 or cand2d.size(1) < 2:
        raise RuntimeError(
            f"_build_sampling_candidates returned unexpected shape: {tuple(cand2d.shape)}"
        )
    if cand2d.size(0) != int(ctx_id.numel()):
        raise RuntimeError(
            f"_build_sampling_candidates batch mismatch: cand_rows={cand2d.size(0)} ctx_rows={int(ctx_id.numel())}"
        )
    ctx_flat = ctx_id.reshape(-1).to(device=cand2d.device, dtype=torch.long)
    if bool((cand2d[:, 0] != ctx_flat).any()):
        raise RuntimeError("unexpected candidate layout: first column is not ctx_id")

    cand = cand2d[:, 1:].reshape(-1)
    cand = cand[cand.ne(-1)]
    if mask_id is not None:
        cand = cand[cand.ne(int(mask_id))]
    if ctx_flat.numel() > 0:
        for c in torch.unique(ctx_flat):
            cand = cand[cand.ne(c)]
    return cand


@torch.no_grad()
def sample_autoregressive(
    model,
    start_ids: torch.Tensor,
    start_levels: torch.Tensor,
    max_len: int,
    *,
    temperature: float = 1.0,
    top_p: float = 0.9,
    constrain: bool = True,
    offs_starts_t: Optional[torch.Tensor] = None,
    n_k_t: Optional[torch.Tensor] = None,
    mask_id: Optional[int] = None,
    rand_k: int = 256,
    same_level_k: int = 256,
    max_cands: int = 2048,
    walker=None,
    debug: bool = False,
):
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    if rand_k < 0:
        raise ValueError(f"rand_k must be >= 0, got {rand_k}")
    if same_level_k < 0:
        raise ValueError(f"same_level_k must be >= 0, got {same_level_k}")
    if max_cands <= 0:
        raise ValueError(f"max_cands must be > 0, got {max_cands}")
    if max_len <= 0:
        raise ValueError(f"max_len must be > 0, got {max_len}")

    device = start_ids.device
    seq = start_ids.clone()
    lev = start_levels.clone()

    core = _unwrap(model)
    V_gid = int(core.out.out_features)
    head = core.out

    Tleft = int(max_len) - int(seq.numel())
    if Tleft <= 0:
        return seq, lev

    def _decoder_call(decoder, z, **kwargs):
        try:
            sig = inspect.signature(decoder.forward)
            allowed = set(sig.parameters.keys())
            fkwargs = {k: v for k, v in kwargs.items() if k in allowed}
        except Exception:
            fkwargs = {}
        try:
            return decoder(z, **fkwargs)
        except TypeError:
            return decoder(z)

    for _ in range(Tleft):
        z = core.bridge.forward_inputs(seq[None, :], levels=lev[None, :], orients=None)
        h_last = _decoder_call(core.decoder, z, extra_block_mask=None, extra_bias=None)[
            :, -1, :
        ]

        if not constrain:
            logits = head(h_last).float() / max(1e-6, float(temperature))
            if mask_id is not None and 0 <= int(mask_id) < V_gid:
                logits[0, int(mask_id)] = -1e9
            probs = torch.softmax(
                logits - logits.max(dim=-1, keepdim=True).values, dim=-1
            )
            if V_gid > 4 and float(top_p) < 1.0:
                nucleus_batched_(probs, float(top_p))
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            next_id = int(torch.multinomial(probs[0], 1).item())

        else:
            if offs_starts_t is not None and offs_starts_t.device != device:
                offs_starts_t = offs_starts_t.to(device=device)
            if n_k_t is not None and n_k_t.device != device:
                n_k_t = n_k_t.to(device=device)

            idx = None

            if walker is not None and hasattr(walker, "candidate_neighbors_for_gid"):
                try:
                    ctx_gid = int(seq[-1].item())
                    neighbor_gids = walker.candidate_neighbors_for_gid(
                        ctx_gid,
                        seq_gids=None,
                        include_self=False,
                    )
                    if neighbor_gids is not None and len(neighbor_gids) > 0:
                        idx = torch.tensor(
                            neighbor_gids, device=device, dtype=torch.long
                        )
                        idx = idx[(idx >= 0) & (idx < V_gid)]
                        if idx.numel() > 1:
                            idx = torch.unique(idx, sorted=False)
                        if idx.numel() == 0:
                            idx = None
                except Exception as e:
                    idx = None

            if idx is None and (offs_starts_t is not None) and (n_k_t is not None):
                cand = build_sampling_candidates_1d(
                    core=core,
                    ctx_id=seq[-1].view(1),
                    h_last=h_last,
                    offs_starts_t=offs_starts_t,
                    n_k_t=n_k_t,
                    mask_id=mask_id,
                    rand_k=rand_k,
                    same_level_k=same_level_k,
                    max_cands=max_cands,
                    debug=debug,
                )
                idx = cand.to(torch.long) if cand.numel() > 0 else None

                if idx is not None and idx.numel() > 1:
                    last_tok = int(seq[-1].item())
                    idx = idx[idx.ne(last_tok)]

            if idx is None and (offs_starts_t is not None) and (n_k_t is not None):
                k_last = int(lev[-1].item()) if lev.numel() > 0 else 0
                k_last = max(0, min(k_last, int(n_k_t.numel() - 1)))
                s = int(offs_starts_t[k_last].item())
                e = s + int(n_k_t[k_last].item())
                if e > s:
                    idx = torch.arange(s, e, device=device, dtype=torch.long)

            if idx is None or idx.numel() == 0:
                idx = torch.arange(0, V_gid, device=device, dtype=torch.long)

            if mask_id is not None and 0 <= int(mask_id) < V_gid:
                idx = idx[idx.ne(int(mask_id))]

            if idx.numel() > 1:
                idx = torch.unique(idx, sorted=False)

            if idx.numel() == 0:
                next_id = int(torch.randint(0, V_gid, (1,), device=device).item())
            else:
                W_sub = safe_index_select_0(head.weight, idx, name="ar/Wsub").to(
                    torch.float32
                )
                b_sub = (
                    safe_index_select_0(head.bias, idx, name="ar/bsub").to(
                        torch.float32
                    )
                    if head.bias is not None
                    else None
                )
                logits_sub = F.linear(h_last.to(torch.float32), W_sub, b_sub).squeeze(0)
                logits_sub = logits_sub / max(1e-6, float(temperature))

                probs_sub = torch.softmax(logits_sub - logits_sub.max().detach(), dim=0)
                if idx.numel() > 4 and float(top_p) < 1.0:
                    nucleus_(probs_sub, float(top_p))
                    probs_sub = probs_sub / probs_sub.sum().clamp_min(1e-12)
                j = int(torch.multinomial(probs_sub, 1).item())
                next_id = int(idx[j].item())

        k = (
            level_for_id(int(next_id), offs_starts_t)
            if (offs_starts_t is not None and n_k_t is not None)
            else 0
        )
        seq = torch.cat([seq, torch.tensor([next_id], device=device, dtype=torch.long)])
        lev = torch.cat([lev, torch.tensor([k], device=device, dtype=torch.long)])

    return seq, lev
