"""
Shared training and evaluation utilities for SLM.

Includes CUDA cleanup helpers, distributed reductions, checkpoint helpers,
index validation, sparse incidence loading, and token-level utility functions.
"""
import os, random, numpy as np
from typing import Optional
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def _cuda_cleanup():
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _sanitize_allocator_env():
    key = "PYTORCH_CUDA_ALLOC_CONF"
    val = os.environ.get(key, "")
    if not val:
        return
    if "max_split_size_mb=" in val:

        os.environ.pop(key, None)
        os.environ[key] = "expandable_segments:True"
    elif "expandable_segments:" not in val:
        os.environ[key] = (
            val + ("," if not val.endswith(",") else "") + "expandable_segments:True"
        )


def _barrier_local(dev, local_rank):
    if dist.is_available() and dist.is_initialized():
        if dev.type == "cuda":

            dist.barrier(device_ids=[local_rank])
        else:
            dist.barrier()


def ddp_allreduce_sums(nll, tok, corr, device):
    if not (dist.is_available() and dist.is_initialized()):
        return nll, tok, corr
    t = torch.tensor([nll, tok, corr], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t[0].item()), float(t[1].item()), float(t[2].item())


def _pack_rng():
    return dict(
        py=random.getstate(),
        np=np.random.get_state(),
        torch_cpu=torch.get_rng_state(),
        torch_cuda=(
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
    )


def nucleus_(probs: torch.Tensor, top_p: float) -> torch.Tensor:

    top_p = float(max(1e-6, min(1.0, top_p)))
    if top_p >= 1.0:
        return probs

    sp, idx = probs.float().clamp_min_(0).sort(dim=-1, descending=True)
    cdf = sp.cumsum(dim=-1)
    cut = cdf > top_p
    cut[..., 0] = False
    sp[cut] = 0

    mass = sp.sum().clamp_min(1e-12)
    if not torch.isfinite(mass) or mass <= 0:

        sp.zero_()
        sp[0] = 1.0
        mass = 1.0

    probs.zero_()
    probs.scatter_(dim=-1, index=idx, src=sp.to(dtype=probs.dtype))
    probs.div_(float(mass.item()))
    return probs


def _build_sampling_candidates(
    *,
    y: torch.Tensor | None,
    ctx: torch.Tensor,
    core,
    batcher,
    topo_cap: int,
    rand_k: int,
    max_cands: int,
    offs_starts_t: torch.Tensor | None = None,
    n_k_t: torch.Tensor | None = None,
    same_level_k: int = 0,
    forbid_id: int | None = None,
) -> torch.Tensor:

    device = y.device
    V = (
        int(core.out.out_features)
        if hasattr(core.out, "out_features")
        else int(core.out.weight.size(0))
    )
    M = int(y.numel())


    if M > 0:
        y_min = int(y.min().item())
        y_max = int(y.max().item())
        if y_min < 0 or y_max >= V:
            raise RuntimeError(f"label OOV: min={y_min} max={y_max} V={V}")

    topo_ids = None
    if topo_cap > 0 and batcher is not None:

        V_graph = int(getattr(batcher, "Ntot", V))
        V_graph = max(0, min(V_graph, V))

        ctx_l = ctx.to(torch.long)
        valid_ctx = (ctx_l >= 0) & (ctx_l < V_graph)

        if V_graph > 0:

            ctx_safe = torch.where(valid_ctx, ctx_l, torch.zeros_like(ctx_l))
            ctx_np = ctx_safe.detach().to("cpu").numpy()

            if hasattr(batcher, "candidate_neighbors_for_gids"):
                topo_np = batcher.candidate_neighbors_for_gids(
                    ctx_np,
                    cap=int(topo_cap),
                    include_self=True,
                )
            else:
                cap = int(topo_cap)
                topo_np = np.full((M, 1 + cap), -1, dtype=np.int64)
                topo_np[:, 0] = ctx_np.astype(np.int64, copy=False)
                for i in range(M):
                    if not bool(valid_ctx[i].item()):
                        continue
                    c = batcher.candidate_neighbors_for_gid(
                        int(ctx_np[i]), include_self=False
                    )
                    if c is None or getattr(c, "size", 0) == 0:
                        continue
                    if c.size > cap:
                        c = c[:cap]
                    topo_np[i, 1 : 1 + int(c.size)] = c
            topo_ids = torch.from_numpy(topo_np[:, 1:]).to(
                device=device, dtype=torch.long
            )

            topo_ids = torch.where(
                (topo_ids >= 0) & (topo_ids < V),
                topo_ids,
                torch.full_like(topo_ids, -1),
            )
            topo_ids = torch.where(
                valid_ctx.unsqueeze(1), topo_ids, torch.full_like(topo_ids, -1)
            )
        else:
            topo_ids = torch.full(
                (M, int(topo_cap)), -1, device=device, dtype=torch.long
            )
    same_ids = None
    if same_level_k > 0 and (offs_starts_t is not None) and (n_k_t is not None):
        same_k = int(same_level_k)
        same_ids = torch.full((M, same_k), -1, device=device, dtype=torch.long)


        V_graph = int(getattr(batcher, "Ntot", V))
        V_graph = max(0, min(V_graph, V))

        ctx_l = ctx.to(torch.long)
        valid_ctx = (ctx_l >= 0) & (ctx_l < V_graph)

        if bool(valid_ctx.any()):
            ctxv = ctx_l[valid_ctx]


            kv = levels_from_ids_t(ctxv, offs_starts_t)
            starts = offs_starts_t.index_select(0, kv)
            sizes = n_k_t.index_select(0, kv).clamp_min(1)

            r = torch.randint(
                0, int(sizes.max().item()), (int(ctxv.numel()), same_k), device=device
            )
            r = r % sizes.unsqueeze(1)
            same_ids[valid_ctx] = starts.unsqueeze(1) + r

        same_ids = torch.where(
            (same_ids >= 0) & (same_ids < V),
            same_ids,
            torch.full_like(same_ids, -1),
        )

    rand_ids = None
    if rand_k > 0:
        rand_ids = torch.randint(
            0, V, (M, int(rand_k)), device=device, dtype=torch.long
        )

    parts = []
    if y is not None:
        parts.append(y.view(M, 1))
    if topo_ids is not None and topo_ids.numel() > 0:
        parts.append(topo_ids)
    if same_ids is not None and same_ids.numel() > 0:
        parts.append(same_ids)
    if rand_ids is not None and rand_ids.numel() > 0:
        parts.append(rand_ids)

    cand = torch.cat(parts, dim=1)
    has_target = (y is not None) and (cand.size(1) > 0)

    if forbid_id is not None and 0 <= int(forbid_id) < V and cand.numel() > 0:
        bad_forbid = cand.eq(int(forbid_id))
        if has_target:
            bad_forbid[:, 0] = False
        if bad_forbid.any():
            cand = cand.masked_fill(bad_forbid, -1)


    if cand.numel() > 0:
        bad = (cand < 0) | (cand >= V)
        if has_target:
            bad[:, 0] = False
        if bad.any():
            cand = cand.masked_fill(bad, -1)

    if cand.size(1) > 1:
        cand[:, 1:] = torch.where(
            cand[:, 1:].eq(y[:, None]), torch.full_like(cand[:, 1:], -1), cand[:, 1:]
        )

    if max_cands > 0 and cand.size(1) > int(max_cands):
        cand = cand[:, : int(max_cands)]

    return cand


@torch.no_grad()
def levels_from_ids_t(ids: torch.Tensor, offs_starts_t: torch.Tensor) -> torch.Tensor:

    if offs_starts_t.dtype != torch.long:
        offs_starts_t = offs_starts_t.to(torch.long)
    if ids.dtype != torch.long:
        ids = ids.to(torch.long)

    n_levels = int(offs_starts_t.numel())
    if n_levels <= 1:
        return torch.zeros_like(ids, dtype=torch.long)

    bounds = offs_starts_t[1:]
    x = ids.clamp_min(0)
    lv = torch.bucketize(x, bounds, right=True)
    return lv.clamp(0, n_levels - 1)


def _check_idx(name, idx, dim_size: int):
    if idx.numel() == 0:
        return
    i_min = int(idx.min())
    i_max = int(idx.max())
    if i_min < 0 or i_max >= dim_size:
        raise RuntimeError(
            f"[{name}] index range [{i_min},{i_max}] outside [0,{dim_size})"
        )


def _nonpad(masklike, pad_id):
    return masklike.ne(pad_id)


def build_incidence_tensors(D_list, device):
    csr_abs, csc_abs = [], []
    for k, D in enumerate(D_list):
        if D is None:
            csr_abs.append(None)
            csc_abs.append(None)
            continue

        A = abs(D).tocsr().astype(np.float32)
        crow = torch.tensor(A.indptr, device=device, dtype=torch.int64)
        col = torch.tensor(A.indices, device=device, dtype=torch.int64)
        val = torch.tensor(A.data, device=device, dtype=torch.float32)
        csr_abs.append(
            torch.sparse_csr_tensor(crow, col, val, size=A.shape, device=device)
        )

        B = abs(D).tocsc().astype(np.float32)
        n_rows, n_cols = B.shape
        cc = torch.tensor(B.indptr, device=device, dtype=torch.int64)
        rr = torch.tensor(B.indices, device=device, dtype=torch.int64)
        vv = torch.tensor(B.data, device=device, dtype=torch.float32)

        assert cc.numel() == n_cols + 1
        assert B.shape == (n_rows, n_cols)
        csc_abs.append(
            torch.sparse_csr_tensor(cc, rr, vv, size=(n_cols, n_rows), device=device)
        )
    return csr_abs, csc_abs


def load_D_list(data_dir: str, kmax: Optional[int] = None):
    if kmax is None:
        D = []
        k = 1
        while True:
            p = os.path.join(data_dir, f"D_k{k}.npz")
            if not os.path.exists(p):
                break
            D.append(sp.load_npz(p).tocsr())
            k += 1
        return D

    D = [None] * kmax
    for k in range(1, kmax + 1):
        p = os.path.join(data_dir, f"D_k{k}.npz")
        D[k - 1] = sp.load_npz(p).tocsr() if os.path.exists(p) else None
    return D


def _sanitize_cand_np(cand: np.ndarray, V: int) -> np.ndarray:
    if cand is None:
        return np.empty((0,), dtype=np.int64)
    cand = np.asarray(cand, dtype=np.int64).ravel()
    if cand.size == 0:
        return cand
    bad = (cand < 0) | (cand >= int(V))
    if bad.any():
        bad_vals = cand[bad]
        raise ValueError(
            f"Invalid candidate ids: {bad_vals[:20]} (showing up to 20), V={V}, n_bad={bad_vals.size}"
        )
    return cand


def ensure_optimizer_has_trainable_params(
    opt: torch.optim.Optimizer,
    model: nn.Module,
    weight_decay: float,
    *,
    tie_by_storage: bool = True,
) -> int:
    """
    Synchronizes the optimizer with the model's current parameters.
    - Prevents duplicate parameter registration.
    - Corrects 'Weight Decay' for biases/1D tensors (Standard for Transformers).
    - Avoids creating redundant optimizer groups to maintain performance.
    """

    existing_ptrs = set()
    existing_ids = set()

    decay_group = None
    no_decay_group = None

    for g in opt.param_groups:

        g_wd = g.get("weight_decay", 0.0)
        if g_wd == float(weight_decay):
            decay_group = g
        elif g_wd == 0.0:
            no_decay_group = g

        for p in g.get("params", []):
            existing_ids.add(id(p))
            if tie_by_storage:

                existing_ptrs.add(p.data_ptr())

    new_decay, new_no_decay = [], []

    for n, p in model.named_parameters():
        if not p.requires_grad or p.numel() == 0:
            continue

        if id(p) in existing_ids:
            continue


        if tie_by_storage:
            ptr = p.data_ptr()
            if ptr in existing_ptrs:
                continue
            existing_ptrs.add(ptr)

        if p.dim() == 1 or n.endswith(".bias"):
            new_no_decay.append(p)
        else:
            new_decay.append(p)



    added_count = 0
    if new_decay:
        if decay_group is not None:
            decay_group["params"].extend(new_decay)
        else:
            opt.add_param_group(
                {"params": new_decay, "weight_decay": float(weight_decay)}
            )
        added_count += len(new_decay)

    if new_no_decay:
        if no_decay_group is not None:
            no_decay_group["params"].extend(new_no_decay)
        else:
            opt.add_param_group({"params": new_no_decay, "weight_decay": 0.0})
        added_count += len(new_no_decay)

    return added_count


def primary_labels_and_inputs(
    batch,
    is_causal,
    V_model,
    MASK_ID,
    mlm_prob=None,
    *,
    input_pad_id: int = -1,
    label_pad_id: int = -100,
):
    """Prepare causal (AR) input/target pairs by shifting the sequence."""
    orients = getattr(batch, "orients", None)
    dec_in = batch.input_ids[:, :-1].contiguous()
    tgt = batch.input_ids[:, 1:].contiguous()
    levels = batch.levels[:, :-1].contiguous()
    pos2 = batch.pos2simp[:, :-1].contiguous()
    ori = orients[:, :-1].contiguous() if orients is not None else None

    if input_pad_id >= 0:
        tgt = tgt.masked_fill(tgt.eq(input_pad_id), label_pad_id)
    return dec_in, tgt, levels, pos2, ori


def _build_head_maps(heads):
    names = [h[0] for h in heads]
    sizes = [int(h[1]) for h in heads]
    name2idx = {n: i for i, n in enumerate(names)}
    return names, sizes, name2idx


def _validate_targets_or_raise(labels, pad_id, heads, label_ranges, modality_ids=None):
    names, sizes, name2idx = _build_head_maps(heads)
    lab = labels.view(-1)

    if modality_ids is not None:
        mod = modality_ids.view(-1)
        keep = _nonpad(lab, pad_id)
        if (mod[keep] < 0).any() or (mod[keep] >= len(heads)).any():
            raise ValueError("modality_ids out of range for kept labels.")

        for h, V in enumerate(sizes):
            sel = keep & (mod == h)
            if sel.any():
                mx = int(lab[sel].max().item())
                if mx >= V or (lab[sel] < 0).any():
                    raise ValueError(
                        f"Targets out of range for head{h} V={V}: sample={lab[sel][:8].tolist()}"
                    )

    elif label_ranges is not None:
        keep = _nonpad(lab, pad_id)

        for name, (lo, hi) in label_ranges.items():
            if lo < 0 or hi < lo:
                raise ValueError(f"Bad range for {name}: [{lo},{hi}]")

        if keep.any():
            gmax = int(lab[keep].max().item())
            gmin = int(lab[keep].min().item())
            glo = min(lo for lo, _ in label_ranges.values())
            ghi = max(hi for _, hi in label_ranges.values())
            if gmin < glo or gmax > ghi:
                raise ValueError(
                    f"Global labels outside any label range: sample={lab[keep][:8].tolist()}"
                )
    else:
        raise ValueError("Need modality_ids or label_ranges.")


def _cpuify_optimizer_state(state_dict):
    out = {}
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().to("cpu")
        elif isinstance(v, dict):
            out[k] = _cpuify_optimizer_state(v)
        elif isinstance(v, (list, tuple)):
            out[k] = [
                x.detach().to("cpu") if isinstance(x, torch.Tensor) else x for x in v
            ]
        else:
            out[k] = v
    return out


def _should_keep_fp32(name: str, t: torch.Tensor) -> bool:
    return t.dim() == 1 or name.endswith(("bias", "ln.weight", "norm.weight"))


def _unwrap(model):
    return model.module if isinstance(model, DDP) else model


def _anchor_device_dtype(m: nn.Module):
    for p in m.parameters(recurse=True):
        return p.device, p.dtype
    for b in m.buffers(recurse=True):
        return b.device, b.dtype
    dev = (
        torch.device(f"cuda:{torch.cuda.current_device()}")
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    return dev, torch.float32


def safe_index_select_0(
    W: torch.Tensor, idx: torch.Tensor, *, name: str
) -> torch.Tensor:
    if idx.numel() == 0:
        return W.index_select(0, idx)
    if idx.dtype != torch.long:
        idx = idx.to(dtype=torch.long)
    _check_idx(name, idx, int(W.size(0)))
    return W.index_select(0, idx)


def atomic_save_ckpt(
    step,
    out_dir,
    model,
    optimizer=None,
    scheduler=None,
    *,
    args=None,
    epoch=None,
    batcher=None,
    keep_last=2,
    save_opt_every=5000,
    save_dtype=torch.float16,
    save_rng=True,
    runtime_knobs=None,
    best_val: float | None = None,
    no_improve: int | None = None,
):
    os.makedirs(out_dir, exist_ok=True)
    rank = int(os.environ.get("RANK", "0"))

    if rank == 0:
        pid = os.getpid()
        tmp = os.path.join(out_dir, f".ckpt_{step:07d}.{rank}.{pid}.pt.tmp")
        dst = os.path.join(out_dir, f"ckpt_{step:07d}.pt")

        core = _unwrap(model)
        state = {
            "step": step,
            "epoch": int(epoch) if epoch is not None else None,
            "args": vars(args) if args is not None else None,
            "model": {
                k: (
                    v.detach().to(
                        device="cpu",
                        dtype=(
                            save_dtype
                            if (v.is_floating_point() and not _should_keep_fp32(k, v))
                            else None
                        ),
                        copy=True,
                    )
                )
                for k, v in core.state_dict().items()
            },
        }

        if (best_val is not None) or (no_improve is not None):
            state["train_state"] = {
                "best_val": (float(best_val) if best_val is not None else None),
                "no_improve": (int(no_improve) if no_improve is not None else None),
            }
        want_opt = (save_opt_every in (None, 0)) or (step % save_opt_every == 0)
        if optimizer is not None and want_opt:
            try:
                state["optimizer"] = _cpuify_optimizer_state(optimizer.state_dict())
            except Exception:
                state["optimizer"] = None
        if scheduler is not None and want_opt:
            try:
                state["scheduler"] = scheduler.state_dict()
            except Exception:
                state["scheduler"] = None
        if save_rng:
            state["rng"] = _pack_rng()
        if batcher is not None:
            try:
                state["batcher"] = {
                    "rng": batcher.rng.bit_generator.state,
                }
            except Exception:
                state["batcher"] = None
        state["runtime_knobs"] = runtime_knobs

        torch.save(state, tmp)
        os.replace(tmp, dst)


        try:
            _dfd = os.open(out_dir, os.O_RDONLY)
            os.fsync(_dfd)
            os.close(_dfd)
        except OSError:
            pass

        files = sorted(
            f
            for f in os.listdir(out_dir)
            if f.startswith("ckpt_") and f.endswith(".pt") and f[5:-3].isdigit()
        )
        for f in files[:-keep_last]:
            try:
                os.remove(os.path.join(out_dir, f))
            except FileNotFoundError:
                pass


def atomic_copy(src: str, dst: str):
    dirname = os.path.dirname(dst)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    tmp = dst + ".tmp"
    import shutil

    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
