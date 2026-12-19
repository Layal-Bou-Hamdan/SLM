"""
Train or evaluate the SLM pretraining model.

This entry point wires together argument parsing, data loading, random-walk
sampling, losses, distributed training, checkpointing, and evaluation logging.

Usage:
  python <script> --data_dir path/to/complex --out_dir path/to/run
"""
import os, time, random, math, sys, json, re
from typing import Optional, Tuple


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import signal
from datetime import timedelta
from contextlib import nullcontext
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torch.amp import autocast
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from src.slm_args import parse_args
from src.slm_architect import GraphLMPretrainer
from src.slm_utils import (
    _anchor_device_dtype,
    _cuda_cleanup,
    _sanitize_allocator_env,
    _barrier_local,
    ddp_allreduce_sums,
    _unwrap,
    atomic_save_ckpt,
    atomic_copy,
    _check_idx,
    _validate_targets_or_raise,
    levels_from_ids_t,
    build_incidence_tensors,
    load_D_list,
    ensure_optimizer_has_trainable_params,
    primary_labels_and_inputs,
)
from src.slm_sampling import (
    split_ids_by_level,
    sample_autoregressive,
    generate_completion,
    completion_metrics_extended,
    CompletionMetrics,
)
from src.slm_randomwalk import MultiKRandomWalkBatcher
from src.slm_loss import (
    sgns_loss,
    walk_token_alignment_loss,
)
import warnings

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")
warnings.filterwarnings("ignore", message=r"The epoch parameter in `scheduler\.step\(\)` was not necessary.*")

from types import SimpleNamespace

if "CFG" not in globals():
    CFG = SimpleNamespace()

setattr(CFG, "input_pad_id", getattr(CFG, "input_pad_id", -1))
setattr(CFG, "label_pad_id", getattr(CFG, "label_pad_id", -100))
setattr(CFG, "pad_id", CFG.label_pad_id)


def _infer_causal_target_level(data_dir: str) -> Optional[int]:
    """
    Infer a causal target level from the train-complex directory name or split metadata.
    """
    norm = os.path.normpath(str(data_dir))
    for part in reversed(norm.split(os.sep)):
        m = re.fullmatch(r"train_complex_k(\d+)", part)
        if m is not None:
            return int(m.group(1))

    parent = os.path.dirname(norm)
    if parent and os.path.isdir(parent):
        for name in sorted(os.listdir(parent)):
            m = re.fullmatch(r"split_meta_k(\d+)\.npz", name)
            if m is None:
                continue
            meta_path = os.path.join(parent, name)
            try:
                with np.load(meta_path) as meta:
                    return int(meta["target_level"])
            except Exception:
                continue
    return None


def _parse_level_prob_floor(s: str):
    """Parse --level_prob_floor JSON string e.g. '{"1":0.7}' → {1: 0.7}, or None if empty."""
    s = (s or "").strip()
    if not s:
        return None
    return {int(k): float(v) for k, v in json.loads(s).items()}


def _parse_walk_levels(s: str):
    """Parse --walk_levels comma list, e.g. '0' or '0,1'; None means all active levels."""
    s = (s or "").strip()
    if not s:
        return None
    levels = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        levels.append(int(part))
    return levels or None


def _parse_int_levels(s: str):
    s = (s or "").strip()
    if not s:
        return None
    return [int(x) for x in s.split(",") if x.strip()]


def _parse_level_weights(s: str):
    s = (s or "").strip()
    if not s:
        return None
    out = {}
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if any(":" in p for p in parts):
        for part in parts:
            k, v = part.split(":", 1)
            out[int(k.strip())] = float(v.strip())
    else:
        for k, v in enumerate(parts):
            out[int(k)] = float(v)
    return out or None


def main():
    args = parse_args()
    objective_name = str(getattr(args, "objective", "sgns")).strip().lower()
    is_sgns_objective = objective_name == "sgns"
    sgns_levels_filter = _parse_int_levels(getattr(args, "sgns_levels", ""))
    sgns_level_weights = _parse_level_weights(getattr(args, "sgns_level_weights", ""))
    input_pad_id = int(getattr(args, "input_pad_id", -1))
    label_pad_id = int(getattr(args, "label_pad_id", -100))
    CFG.input_pad_id = input_pad_id
    CFG.label_pad_id = label_pad_id
    CFG.pad_id = label_pad_id
    val_split_mod = int(max(1, int(getattr(args, "val_split_mod", 1))))
    val_split_idx = int(getattr(args, "val_split_idx", 0))
    val_split_idx = max(0, min(val_split_idx, val_split_mod - 1))
    val_split_unit = str(getattr(args, "val_split_unit", "sequence")).strip().lower()
    if val_split_unit not in ("target", "sequence"):
        val_split_unit = "sequence"
    train_exclude_val_split = bool(int(getattr(args, "train_exclude_val_split", 0)))
    test_split_idx = int(getattr(args, "test_split_idx", -1))
    if test_split_idx >= 0 and (val_split_unit != "sequence" or
                               test_split_idx >= val_split_mod or test_split_idx == val_split_idx or
                               not train_exclude_val_split):
        raise ValueError("Test bucket requires sequence splitting, training exclusion, and a distinct valid index")
    completion_sample_div = int(max(1, int(getattr(args, "completion_sample_div", 10))))
    completion_sample_mod = int(max(1, int(getattr(args, "completion_sample_mod", 1))))

    def _gid_in_val_split_t(ids: torch.Tensor) -> torch.Tensor:
        if val_split_mod <= 1:
            return torch.zeros_like(ids, dtype=torch.bool)
        x = ids.to(dtype=torch.long)
        out = torch.zeros_like(x, dtype=torch.bool)
        valid = x.ge(0)
        if bool(valid.any()):
            xv = x[valid]
            h = (xv * 1103515245 + 12345).bitwise_and(0x7FFFFFFF)
            out[valid] = h.remainder(val_split_mod).eq(val_split_idx)
        return out

    def _seq_in_val_split_t(seq_ids: torch.Tensor, split_idx=None) -> torch.Tensor:
        selected_idx = val_split_idx if split_idx is None else int(split_idx)

        if val_split_mod <= 1:
            b = int(seq_ids.size(0)) if seq_ids.dim() >= 1 else 0
            return torch.zeros((b,), device=seq_ids.device, dtype=torch.bool)
        x = seq_ids.to(dtype=torch.long)
        if x.dim() == 1:
            out = torch.zeros_like(x, dtype=torch.bool)
            valid = x.ge(0)
            if bool(valid.any()):
                xv = x[valid]
                h = (xv * 1103515245 + 12345).bitwise_and(0x7FFFFFFF)
                out[valid] = h.remainder(val_split_mod).eq(selected_idx)
            return out
        if x.dim() != 2:
            raise ValueError(
                f"seq split expects rank-1 or rank-2 ids, got shape={tuple(x.shape)}"
            )
        B, T = int(x.size(0)), int(x.size(1))
        out = torch.zeros((B,), device=x.device, dtype=torch.bool)
        if B <= 0 or T <= 0:
            return out
        prefix = x[:, : min(16, T)].clamp_min(0)
        h = torch.full((B,), 2166136261, device=x.device, dtype=torch.long)
        for j in range(int(prefix.size(1))):
            h = (h ^ (prefix[:, j] + 1)).bitwise_and(0x7FFFFFFF)
            h = (h * 16777619).bitwise_and(0x7FFFFFFF)
        out = h.remainder(val_split_mod).eq(selected_idx)
        return out

    def _seq_mask_flat(batch_ids: torch.Tensor, flat_len: int, split_idx=None) -> torch.Tensor:

        B = int(batch_ids.size(0))
        if B <= 0:
            return torch.zeros((flat_len,), device=batch_ids.device, dtype=torch.bool)
        per_seq = _seq_in_val_split_t(batch_ids, split_idx)
        T = int(max(1, flat_len // B))
        return per_seq.unsqueeze(1).expand(B, T).reshape(-1)[:flat_len]

    def _log_knobs(args):
        knobs = dict(
            lr=args.lr,
            warmup_steps=args.warmup_steps,
            lr_schedule=args.lr_schedule,
            min_lr=args.min_lr,
        )
        print(
            "[runtime]",
            {k: int(v) if isinstance(v, bool) else v for k, v in knobs.items()},
            flush=True,
        )
        return knobs

    knobs = _log_knobs(args) if int(os.environ.get("RANK", "0")) == 0 else None

    causal_target_level = int(getattr(args, "causal_target_level", -1))
    if causal_target_level == -2:
        inferred_level = _infer_causal_target_level(args.data_dir)
        if inferred_level is None:
            raise ValueError(
                "--causal_target_level=-2 requested auto-inference, but no "
                "train_complex_k{level} or split_meta_k{level}.npz could be "
                f"resolved from data_dir={args.data_dir}"
            )
        causal_target_level = int(inferred_level)
    args.causal_target_level = causal_target_level
    use_exact_level_causal = (
        str(getattr(args, "objective", "")).strip() == "causal"
        and int(getattr(args, "causal_target_level", -1)) >= -1
    )
    use_all_levels_causal = (
        use_exact_level_causal and int(args.causal_target_level) == -1
    )

    base_out_dir = args.out_dir
    obj = str(getattr(args, "objective", "")).strip()
    if obj:
        args.out_dir = os.path.join(base_out_dir, obj)
    cache_dir = args.out_dir

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", 0)))
    _sanitize_allocator_env()
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_master = rank == 0
    if is_master:
        os.makedirs(args.out_dir, exist_ok=True)
    log_file = None
    if is_master:
        log_path = os.path.join(args.out_dir, f"train_rank{rank}.log")

        log_file = open(log_path, "a", buffering=1)
    if is_master:
        os.makedirs(cache_dir, exist_ok=True)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    log_all_ranks = bool(int(os.getenv("SLM_LOG_ALL_RANKS", "1")))

    def log(*msgs, rank0_only: bool = True, file=None) -> None:
        """
        Log to stdout (or given file) and to train_rankX.log.
        Accepts multiple positional arguments like print().
        """
        if rank0_only and (not is_master) and (not log_all_ranks):
            return
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        msg = " ".join(str(m) for m in msgs)
        line = f"[{ts}] {msg}"

        out = file if file is not None else sys.stdout
        print(line, file=out, flush=True)

        if log_file is not None:
            log_file.write(line + "\n")
            log_file.flush()

    if is_master:
        log(
            f"[train-config] epochs={args.epochs} "
            f"steps_per_epoch={args.steps_per_epoch} "
            f"seq_len={args.seq_len} "
            f"batch_tokens={args.batch_tokens} "
            f"grad_accum={args.grad_accum}",
        )
        if is_sgns_objective:
            log(f"[sgns-config] levels={sgns_levels_filter} weights={sgns_level_weights} "
                f"reduction={args.sgns_reduction} seed={args.seed} "
                f"window={args.sgns_window} negatives={args.sgns_negatives}")
            log(f"[ablation-config] use_orient={args.use_orient} "
                f"use_boundary_emb={args.use_boundary_emb} walk_type={args.walk_type}")
        if val_split_mod > 1:
            log(
                f"[split] val_split_mod={val_split_mod} val_split_idx={val_split_idx} val_split_unit={val_split_unit} "
                f"train_exclude_val_split={int(train_exclude_val_split)}"
            )
    dev = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = dev.type == "cuda"
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if dev.type == "cuda" else "gloo"
        to_min = int(os.getenv("PG_TIMEOUT_MIN", "180"))
        dist.init_process_group(
            backend=backend,
            init_method="env://",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(minutes=to_min),
        )

    if dev.type == "cuda":
        n = torch.cuda.device_count()
        if local_rank < n:
            torch.cuda.set_device(local_rank)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    base = int(args.seed)
    torch.manual_seed(base + rank)
    np.random.seed(base + rank)
    random.seed(base + rank)

    kmax_tokens = int(args.kmax)
    use_top_cofaces = bool(int(getattr(args, "use_top_cofaces", 0)))
    D_top_extra = None
    if use_top_cofaces:

        D_list_full = load_D_list(args.data_dir, kmax=int(kmax_tokens) + 1)
        D_list = D_list_full[: int(kmax_tokens)]
        if len(D_list_full) > int(kmax_tokens):
            D_top_extra = D_list_full[int(kmax_tokens)]
    else:
        D_list = load_D_list(args.data_dir, kmax=int(kmax_tokens))
    n_k_all = [D_list[0].shape[0] if len(D_list) > 0 and D_list[0] is not None else 0]
    for k in range(1, len(D_list) + 1):
        n_k_all.append(D_list[k - 1].shape[1] if D_list[k - 1] is not None else 0)
    offs_all = [0]
    for nk in n_k_all:
        offs_all.append(offs_all[-1] + int(nk))

    assert sum(n_k_all) == offs_all[-1]
    Ntot_full = int(offs_all[-1])
    if int(getattr(args, "mask_id", -1)) >= 0:
        if int(args.mask_id) != Ntot_full:
            raise ValueError(
                f"mask_id must be -1 (append) or exactly Ntot_full={Ntot_full} "
                f"to keep MASK outside label range [0,{Ntot_full-1}]. "
                f"Got mask_id={args.mask_id}."
            )

    visited_epoch_local = torch.zeros(Ntot_full, dtype=torch.int32, device=dev)
    offs_starts_t = torch.tensor(offs_all[:-1], device=dev, dtype=torch.long)
    n_k_t = torch.tensor(n_k_all, device=dev, dtype=torch.long)

    kmax = len(n_k_all) - 1
    args.kmax = kmax
    k_bounds = [(offs_all[i], offs_all[i] + n_k_all[i]) for i in range(kmax + 1)]
    V_model = Ntot_full + 1
    MASK_ID = Ntot_full
    CFG.mask_id = MASK_ID
    CFG.heads = [("simplices", Ntot_full, [])]
    CFG.label_ranges = {"simplices": [0, Ntot_full - 1]}
    lo, hi = CFG.label_ranges["simplices"]
    assert MASK_ID < lo or MASK_ID > hi
    log(f"[data] kmax={args.kmax} levels={n_k_all} total={Ntot_full} vocab={V_model}")

    walk_tok_base_w = float(getattr(args, "walk_tok_align_weight", 0.0))
    walk_tok_eff_w = walk_tok_base_w
    setattr(args, "walk_tok_align_weight_effective", walk_tok_eff_w)
    setattr(args, "walk_tok_align_struct_proxy", float("nan"))

    _causal_target_level = int(getattr(args, "causal_target_level", -1))

    _causal_level_decay = float(getattr(args, "causal_level_decay", 0.0))
    if _causal_target_level >= 0:
        _causal_decay_weights = []
        for _kk in range(len(k_bounds)):
            if _kk == _causal_target_level:
                _w = 1.0
            elif _causal_level_decay > 0.0:
                _w = float(_causal_level_decay ** abs(_kk - _causal_target_level))
            else:
                _w = 0.0
            _causal_decay_weights.append(_w)
        if any(
            (_kk != _causal_target_level) and (_w > 0.0)
            for _kk, _w in enumerate(_causal_decay_weights)
        ):
            _weights_msg = ", ".join(
                f"k{_kk}={_w:.3f}" for _kk, _w in enumerate(_causal_decay_weights)
            )
            log(
                f"[causal] target_level={_causal_target_level} with distance-decayed "
                f"multilevel supervision ({_weights_msg})"
            )
        else:
            log(
                f"[causal] restricting LM supervision to target_level={_causal_target_level}"
            )
    elif use_all_levels_causal:
        log("[causal] using exact per-level losses over all simplex levels")
    else:
        log("[causal] using exact per-level CE")

    offs_short = offs_all[:-1]

    def PLI(batch):
        return primary_labels_and_inputs(
            batch,
            is_causal=True,
            V_model=V_model,
            MASK_ID=MASK_ID,
            input_pad_id=input_pad_id,
            label_pad_id=label_pad_id,
        )

    def _apply_causal_level_restriction(
        targets: torch.Tensor,
        levels_tensor: Optional[torch.Tensor],
    ) -> torch.Tensor:
        target_k = int(getattr(args, "causal_target_level", -1))
        if target_k < 0 or levels_tensor is None:
            return targets
        if float(getattr(args, "causal_level_decay", 0.0)) > 0.0:
            return targets
        if targets.shape != levels_tensor.shape:
            raise ValueError(
                "causal level restriction expects targets/levels to have the same shape, "
                f"got {tuple(targets.shape)} vs {tuple(levels_tensor.shape)}"
            )
        return targets.masked_fill(levels_tensor.ne(target_k), CFG.label_pad_id)

    def _exact_level_logits(
        core, hs: torch.Tensor, level_k: int
    ) -> tuple[torch.Tensor, int]:
        lo, hi = k_bounds[int(level_k)]
        head = core.out
        W = head.weight[lo:hi]
        b = head.bias[lo:hi] if getattr(head, "bias", None) is not None else None
        logits = F.linear(hs.to(dtype=W.dtype), W, b)
        return logits.float(), int(lo)

    def _exact_level_ce(
        core,
        hs: torch.Tensor,
        y_gid: torch.Tensor,
        level_k: int,
        *,
        chunk_size: int,
    ) -> tuple[torch.Tensor, int, int]:
        lo, hi = k_bounds[int(level_k)]
        valid = y_gid.ne(int(CFG.label_pad_id)) & y_gid.ne(int(MASK_ID))
        valid = valid & y_gid.ge(int(lo)) & y_gid.lt(int(hi))
        if not bool(valid.any()):
            z = hs.new_zeros((), dtype=torch.float32)
            return z, 0, 0

        H = hs[valid]
        y_local = (y_gid[valid] - int(lo)).to(torch.long)
        total = int(y_local.numel())
        if total <= 0:
            z = hs.new_zeros((), dtype=torch.float32)
            return z, 0, 0

        loss_sum = hs.new_zeros((), dtype=torch.float32)
        correct = 0
        step_sz = max(1, int(chunk_size))
        for s in range(0, total, step_sz):
            e = min(total, s + step_sz)
            logits, _ = _exact_level_logits(core, H[s:e], int(level_k))
            ys = y_local[s:e]
            loss_sum = loss_sum + F.cross_entropy(logits, ys, reduction="sum")
            correct += int((logits.argmax(dim=-1) == ys).sum().item())

        return loss_sum / float(total), total, correct

    def _all_level_ce(
        core,
        hs: torch.Tensor,
        y_gid: torch.Tensor,
        *,
        chunk_size: int,
    ) -> tuple[torch.Tensor, float]:
        weighted_loss = hs.new_zeros((), dtype=torch.float32)
        weighted_count = 0.0
        for kk in range(len(k_bounds)):
            level_loss, level_count, _ = _exact_level_ce(
                core, hs, y_gid, kk, chunk_size=chunk_size
            )
            if level_count <= 0:
                continue
            weighted_loss = weighted_loss + (level_loss * float(level_count))
            weighted_count += float(level_count)
        if weighted_count <= 0.0:
            return hs.new_zeros((), dtype=torch.float32), 0.0
        return weighted_loss / weighted_count, weighted_count

    def _weighted_target_level_ce(
        core,
        hs: torch.Tensor,
        y_gid: torch.Tensor,
        target_k: int,
        *,
        chunk_size: int,
    ) -> tuple[torch.Tensor, float]:
        weights = []
        decay = float(getattr(args, "causal_level_decay", 0.0))
        for kk in range(len(k_bounds)):
            if kk == int(target_k):
                weights.append(1.0)
            elif decay > 0.0:
                weights.append(float(decay ** abs(kk - int(target_k))))
            else:
                weights.append(0.0)

        weighted_loss = hs.new_zeros((), dtype=torch.float32)
        weighted_count = 0.0
        for kk, wk in enumerate(weights):
            if wk <= 0.0:
                continue
            level_loss, level_count, _ = _exact_level_ce(
                core, hs, y_gid, kk, chunk_size=chunk_size
            )
            if level_count <= 0:
                continue
            weighted_loss = weighted_loss + (level_loss * float(wk * level_count))
            weighted_count += float(wk * level_count)

        if weighted_count <= 0.0:
            return hs.new_zeros((), dtype=torch.float32), 0.0
        return weighted_loss / weighted_count, weighted_count

    csr_abs, csc_abs = build_incidence_tensors(D_list, device=torch.device("cpu"))
    for tlist in (csr_abs, csc_abs):
        for i, t in enumerate(tlist):
            if t is None:
                continue
            crow = t.crow_indices()
            col = t.col_indices()
            val = t.values()
            if torch.cuda.is_available():
                crow = crow.pin_memory()
                col = col.pin_memory()
                val = val.pin_memory()
            tlist[i] = torch.sparse_csr_tensor(
                crow, col, val, size=t.size(), device="cpu"
            )


    for kk in range(len(n_k_t) - 1):
        if csr_abs[kk] is None:
            continue
        assert int(csr_abs[kk].size(0)) == int(
            n_k_t[kk]
        ), f"csr_abs[{kk}].rows={int(csr_abs[kk].size(0))} vs n_k[{kk}]={int(n_k_t[kk])}"
        assert int(csr_abs[kk].size(1)) == int(
            n_k_t[kk + 1]
        ), f"csr_abs[{kk}].cols={int(csr_abs[kk].size(1))} vs n_k[{kk+1}]={int(n_k_t[kk+1])}"

    assert int(args.seq_len) >= 1
    on = GraphLMPretrainer(
        args, vocab_size=V_model, k_bounds=k_bounds, D_list=D_list
    ).to(dev)
    on.causal_target_level = int(args.causal_target_level)
    on.use_exact_level_causal = bool(use_exact_level_causal)
    if is_master:
        counts = {"total": sum(p.numel() for p in on.parameters()),
                  "trainable": sum(p.numel() for p in on.parameters() if p.requires_grad),
                  "token_embeddings": on.bridge.tok.weight.numel(),
                  "decoder": sum(p.numel() for p in on.decoder.parameters()),
                  "output_head": on.out.weight.numel(),
                  "tied_input_output": on.out.weight is on.bridge.tok.weight,
                  "sequence_model": getattr(args, "sequence_model", "slm")}
        with open(os.path.join(args.out_dir, "parameter_counts.json"), "w") as f:
            json.dump(counts, f, indent=2)
        log(f"[parameters] {counts}")
    owner = on

    owner_dev, _ = _anchor_device_dtype(_unwrap(owner))
    assert all(p.device == owner_dev for p in _unwrap(owner).parameters())

    try:
        if os.getenv("TORCH_COMPILE", "0") == "1":
            on = torch.compile(on, mode="max-autotune", fullgraph=False)
    except Exception:
        pass

    base = _unwrap(on)
    inner = getattr(base, "_orig_mod", base)
    cols_to_rows = None
    if args.precompute_cols_to_rows:
        cols_to_rows = [
            None
            if Dc is None
            else (Dc.indptr.astype(np.int64), Dc.indices.astype(np.int64))
            for Dc in inner.D_csc_abs
        ]
    inner.decomp_idxmap = []
    inner.decomp_heads = nn.ModuleList([])

    step = 0
    epoch = 0

    best_val = float("inf")
    no_improve = 0
    init_from_path = getattr(args, "init_from", "").strip()
    if init_from_path:
        if rank == 0:
            log(f"[init_from] loading weights from: {init_from_path}")
        _if_ckpt = torch.load(init_from_path, map_location="cpu", weights_only=False)
        _if_src = _if_ckpt.get("model", _if_ckpt)
        _if_msd = _unwrap(on).state_dict()
        _if_fixed = {}
        for _k, _v in _if_src.items():
            _ks = _k[len("_orig_mod.") :] if _k.startswith("_orig_mod.") else _k
            _tk = _ks if _ks in _if_msd else (_k if _k in _if_msd else _ks)
            if (
                _tk in _if_msd
                and isinstance(_v, torch.Tensor)
                and isinstance(_if_msd[_tk], torch.Tensor)
            ):
                if _v.shape == _if_msd[_tk].shape:
                    _if_fixed[_tk] = _v.to(_if_msd[_tk].dtype)

        _if_miss = [k for k in _if_msd if k not in _if_fixed]
        _if_unk = [k for k in _if_fixed if k not in _if_msd]
        _unwrap(on).load_state_dict({**_if_msd, **_if_fixed}, strict=False)
        if rank == 0:
            log(
                f"[init_from] loaded {len(_if_fixed)} tensors; "
                f"kept_random={len(_if_miss)} unexpected={len(_if_unk)}"
            )
        del _if_ckpt, _if_src, _if_msd, _if_fixed



        _causal_init_flag = bool(int(getattr(args, "causal_init_out_from_tok", 1)))
        if (
            _causal_init_flag
            and str(getattr(args, "objective", "")).strip() == "causal"
        ):
            _core_i = _unwrap(on)
            _tok_i = getattr(_core_i.bridge, "tok", None)
            if (
                _tok_i is not None
                and hasattr(_core_i, "out")
                and _tok_i.weight.shape == _core_i.out.weight.shape
            ):
                with torch.no_grad():
                    _core_i.out.weight.copy_(_tok_i.weight.detach())
                if rank == 0:
                    log(
                        "[init_from] causal: copied tok.weight → out.weight as head init"
                    )

    _causal_tok_init_done = (
        init_from_path
        and bool(int(getattr(args, "causal_init_out_from_tok", 1)))
        and str(getattr(args, "objective", "")).strip() == "causal"
    )
    if not _causal_tok_init_done:
        with torch.no_grad():
            nn.init.normal_(on.out.weight, mean=0.0, std=1.0 / math.sqrt(args.hidden))
    on.bridge.k0_bounds[:] = torch.tensor([k_bounds[0][0], k_bounds[0][1]], device=dev)
    _dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    _emb_dtype = _dtype_map.get(getattr(args, "embed_dtype", "bf16"), torch.bfloat16)

    if (
        _emb_dtype == torch.float16
        and (dev.type == "cuda")
        and torch.cuda.is_bf16_supported()
        and (not bool(int(getattr(args, "force_fp16", 0))))
    ):
        if is_master:
            log(
                "[dtype] embed_dtype=fp16 requested but bf16 is supported; switching embeddings+head to bf16. Use --force_fp16 1 to override."
            )
        _emb_dtype = torch.bfloat16

    try:
        on.out.to(_emb_dtype)
        if getattr(on.bridge, "tok", None) is not None:
            on.bridge.tok.to(_emb_dtype)
    except Exception:
        pass
    id_free = getattr(on.bridge, "tok", None) is None
    if (int(args.tie_weights) == 1) and (not id_free):
        if (
            hasattr(on.bridge, "tok")
            and on.bridge.tok is not None
            and on.bridge.tok.weight.shape == on.out.weight.shape
        ):
            on.bridge.tok.weight = on.out.weight
    ddp_kwargs = dict(broadcast_buffers=False, find_unused_parameters=False)
    if world_size > 1:
        if dev.type == "cuda":
            on = DDP(
                on, device_ids=[local_rank], output_device=local_rank, **ddp_kwargs
            )
        else:
            on = DDP(on, **ddp_kwargs)

    decay, no_decay, seen = [], [], set()
    for n, p in on.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in seen:
            continue
        seen.add(id(p))
        (no_decay if (p.dim() == 1 or n.endswith("bias")) else decay).append(p)

    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    for pg in opt.param_groups:
        pg.setdefault("initial_lr", pg["lr"])
    use_bf16 = (dev.type == "cuda") and torch.cuda.is_bf16_supported()


    _core_amp = _unwrap(on)
    _head_dtype = None
    try:
        _out = getattr(_core_amp, "out", None)
        _head_dtype = getattr(getattr(_out, "weight", None), "dtype", None)
    except Exception:
        _head_dtype = None

    use_fp16_amp = (
        (dev.type == "cuda")
        and (not use_bf16)
        and (_head_dtype == torch.float16)
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16_amp)

    accum_opt = max(1, int(getattr(args, "grad_accum", 1)))
    micro_total_steps = int(args.epochs) * int(args.steps_per_epoch)
    total_steps = int(math.ceil(micro_total_steps / accum_opt))



    warmup_micro = int(args.warmup_steps)
    warmup_steps = int(math.ceil(max(1, warmup_micro) / accum_opt))

    max_warmup = max(1, int(0.10 * total_steps))
    if warmup_steps > max_warmup:
        if is_master:
            log(
                f"[lr] capping warmup (opt-steps) {warmup_steps} -> {max_warmup} "
                f"(10% of total_steps={total_steps}); grad_accum={accum_opt}"
            )
        warmup_steps = max_warmup

    def _build_lr_scheduler(
        opt,
        args,
        *,
        total_steps: int,
        warmup_steps: int,
        accum_opt: int,
        step_micro: int,
    ):
        """Create an LR scheduler that is robust to optimizer param_group additions mid-run."""

        opt_step = int(step_micro // max(1, accum_opt))
        warm_last = min(opt_step, int(warmup_steps)) - 1
        warmup = LinearLR(
            opt,
            start_factor=1.0 / max(1, int(warmup_steps)),
            end_factor=1.0,
            total_iters=max(1, int(warmup_steps)),
            last_epoch=warm_last,
        )
        if args.lr_schedule == "cosine":
            remain = max(1, int(total_steps) - int(warmup_steps))
            cos_last = max(0, opt_step - int(warmup_steps)) - 1
            cosine = CosineAnnealingLR(
                opt, T_max=remain, eta_min=float(args.min_lr), last_epoch=cos_last
            )
            sched = SequentialLR(
                opt,
                [warmup, cosine],
                milestones=[int(warmup_steps)],
                last_epoch=opt_step - 1,
            )
        else:
            sched = warmup

        for pg in opt.param_groups:
            pg.setdefault("initial_lr", pg["lr"])
        return sched

    sched = _build_lr_scheduler(
        opt,
        args,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        accum_opt=accum_opt,
        step_micro=int(step),
    )

    max_grad_norm = float(getattr(args, "max_grad_norm", 1.0))
    t0 = time.time()

    walk_k_choices = _parse_walk_levels(getattr(args, "walk_levels", ""))

    batcher = MultiKRandomWalkBatcher(
        D_list=D_list,
        walk_type=args.walk_type,
        D_top_extra=D_top_extra,
        n_k=n_k_all,
        offs=offs_short,
        seq_len=args.seq_len,
        batch_tokens=args.batch_tokens,
        device=dev,
        seed=int(args.seed) + rank,
        reset_id=MASK_ID,
        k_choices=walk_k_choices,
        restart_prob=float(getattr(args, "restart_prob", 0.0)),
        forbid_immediate_backtrack=bool(
            int(getattr(args, "forbid_immediate_backtrack", 0))
        ),
        enable_k2_extension=bool(int(getattr(args, "enable_k2_extension", 1))),
        root_sampling="stratified_level",
        max_stay_frac=float(getattr(args, "max_stay_frac", 0.5)),
        k0_no_stay=bool(int(getattr(args, "k0_no_stay", 0))),
        num_workers=int(getattr(args, "batcher_workers", 0)),
        neighbor_cache_size=int(getattr(args, "neighbor_cache_size", 200000)),
        level_prob_floor=_parse_level_prob_floor(getattr(args, "level_prob_floor", "")),
    )

    _val_seed = int(args.seed) + rank + 99999
    val_batcher = MultiKRandomWalkBatcher(
        D_list=D_list,
        walk_type=args.validation_walk_type or args.walk_type,
        D_top_extra=D_top_extra,
        n_k=n_k_all,
        offs=offs_short,
        seq_len=args.seq_len,
        batch_tokens=args.batch_tokens,
        device=dev,
        seed=_val_seed,
        reset_id=MASK_ID,
        k_choices=walk_k_choices,
        restart_prob=float(getattr(args, "restart_prob", 0.0)),
        forbid_immediate_backtrack=bool(
            int(getattr(args, "forbid_immediate_backtrack", 0))
        ),
        enable_k2_extension=bool(int(getattr(args, "enable_k2_extension", 1))),
        root_sampling="stratified_level",
        max_stay_frac=float(getattr(args, "max_stay_frac", 0.5)),
        k0_no_stay=bool(int(getattr(args, "k0_no_stay", 0))),
        num_workers=0,
        neighbor_cache_size=int(getattr(args, "neighbor_cache_size", 200000)),
        level_prob_floor=_parse_level_prob_floor(getattr(args, "level_prob_floor", "")),
    )
    val_batcher.disjoint_starts = bool(args.disjoint_starts)

    Ntot_b = getattr(batcher, "Ntot", None)
    if Ntot_b is None:


        Ntot_b = int(offs_short[-1]) + int(n_k_all[-1])


    batcher.disjoint_starts = bool(args.disjoint_starts)

    class _EMASwap:
        def __enter__(self):
            if not use_ema:
                return
            self._stash = {}
            core = _unwrap(on)
            for n, p in core.named_parameters():
                if not p.requires_grad:
                    continue

                self._stash[n] = p.detach().to("cpu", dtype=ema_store_dtype).clone()

                if n in ema_state:
                    src = ema_state[n]

                    if src.dtype != p.dtype:
                        src = src.to(dtype=p.dtype)
                    p.data.copy_(
                        src, non_blocking=False
                    )

        def __exit__(self, *exc):
            if not use_ema:
                return
            core = _unwrap(on)
            for n, p in core.named_parameters():
                if not p.requires_grad:
                    continue
                src = self._stash[n]
                if src.dtype != p.dtype:
                    src = src.to(dtype=p.dtype)
                p.data.copy_(src, non_blocking=False)
            self._stash = {}

    def run_eval(
        steps: int, compute_completion: bool = True, _batcher=None
    ) -> Tuple[float, dict]:
        _eval_batcher = _batcher if _batcher is not None else batcher
        if bool(getattr(args, "fixed_val_walks", 0)):
            _eval_batcher.rng = np.random.default_rng(int(args.seed) + 100003)
        core0 = _unwrap(on)
        was_training = core0.training
        head = core0.out
        eval_is_sgns = str(getattr(args, "objective", "")).strip() == "sgns"

        nll_sum, tok_sum = 0.0, 0

        completion_metrics_list = []

        pad_id = CFG.label_pad_id

        chunk = int(getattr(args, "exact_vocab_chunk", 100000))

        def _as_float(x, default=float("nan")) -> float:
            if x is None:
                return default
            try:
                if torch.is_tensor(x):
                    x = x.detach().float().item()
                return float(x)
            except Exception:
                return default

        with torch.inference_mode():
            with _EMASwap():
                core = _unwrap(on)
                core.eval()

                for it in range(steps):
                    batch = _eval_batcher.next_batch()

                    dec_in, Tgt, levels, _pos2, orients = PLI(batch)
                    target_levels = (
                        batch.levels[:, 1:].contiguous().to(device=levels.device)
                    )
                    z = core.bridge.forward_inputs(
                        dec_in,
                        levels=levels,
                        orients=orients,
                        tok_emb_override=None,
                    )
                    h_seq = core.decoder(
                        z,
                        src_key_padding_mask=None,
                    )

                    Tgt_eval = Tgt.masked_fill(Tgt.eq(MASK_ID), CFG.label_pad_id)
                    if not eval_is_sgns:
                        Tgt_eval = _apply_causal_level_restriction(Tgt_eval, target_levels)

                    flat_y = Tgt_eval.reshape(-1)
                    flat_H = h_seq.reshape(-1, h_seq.size(-1))
                    valid = flat_y.ne(pad_id) & flat_y.ne(int(MASK_ID))
                    if eval_is_sgns and sgns_levels_filter:
                        center_levels = levels.reshape(-1)
                        allowed = torch.zeros_like(valid)
                        for level in sgns_levels_filter:
                            allowed |= center_levels.eq(level)
                        valid &= allowed & dec_in.reshape(-1).ne(MASK_ID)
                    if val_split_mod > 1:
                        if val_split_unit == "target":
                            valid = valid & _gid_in_val_split_t(flat_y)
                        else:
                            valid = valid & _seq_mask_flat(
                                batch.input_ids.to(device=flat_y.device),
                                int(flat_y.numel()),
                            )
                    ycount = int(valid.sum().item())
                    if ycount > 0:
                        Hf = flat_H[valid]
                        yv = flat_y[valid]
                        if eval_is_sgns:
                            flat_positions = valid.nonzero(as_tuple=False).squeeze(1)
                            T_seq = Tgt_eval.size(1)
                            sup_b = (flat_positions // T_seq).to(dev)
                            sup_t = (flat_positions % T_seq).to(dev)
                            loss_eval = sgns_loss(
                                Hf,
                                sup_b,
                                sup_t,
                                batch.input_ids.to(dev),
                                core,
                                core.k_bounds,
                                window=int(getattr(args, "sgns_window", 5)),
                                n_neg=int(getattr(args, "sgns_negatives", 10)),
                                negative_scope=str(getattr(args, "sgns_negative_scope", "center_level")),
                                input_levels=batch.levels.to(dev),
                                allowed_center_levels=sgns_levels_filter,
                                center_level_weights=sgns_level_weights,
                                same_level_context=bool(int(getattr(args, "sgns_same_level_context", 0))),
                                reduction=args.sgns_reduction,
                            )
                            align_weight = float(args.walk_tok_align_weight)
                            if align_weight > 0:
                                align_eval = walk_token_alignment_loss(
                                    h_seq, dec_in, levels, core, core.k_bounds,
                                    levels_filter=_parse_int_levels(args.walk_tok_align_levels),
                                    max_tokens=args.walk_tok_align_max_tokens,
                                    detach_target=bool(args.walk_tok_align_detach_target),
                                    position_mask=valid,
                                )
                                if align_eval is not None:
                                    loss_eval = loss_eval + align_weight * align_eval
                        elif use_all_levels_causal:
                            loss_eval, _ = _all_level_ce(
                                core, Hf, yv, chunk_size=chunk
                            )
                        else:
                            loss_eval, _ = _weighted_target_level_ce(
                                core,
                                Hf,
                                yv,
                                int(args.causal_target_level),
                                chunk_size=chunk,
                            )
                    else:
                        loss_eval = torch.zeros((), device=dev, dtype=torch.float32)

                    nll_sum += _as_float(loss_eval, 0.0) * int(ycount)
                    tok_sum += int(ycount)

                    if compute_completion and not eval_is_sgns:
                        try:
                            cm = completion_metrics_extended(
                                core,
                                head,
                                batch,
                                _eval_batcher,
                                device=dev,
                                max_scan=500,
                                split_mod=val_split_mod,
                                split_idx=val_split_idx,
                                split_mode=("val" if val_split_mod > 1 else "all"),
                                split_unit=val_split_unit,
                                sample_div=completion_sample_div,
                                sample_mod=completion_sample_mod,
                                level_ranges=k_bounds,
                            )
                            completion_metrics_list.append(cm)
                        except Exception:
                            pass

        if was_training:
            core0.train()

        avg_nll = nll_sum / max(1, tok_sum)
        metrics = {"tok": int(tok_sum)}

        if completion_metrics_list:
            agg_cm = CompletionMetrics.aggregate(completion_metrics_list)
            metrics["completion"] = agg_cm
        else:
            metrics["completion"] = None

        return avg_nll, metrics

    def run_eval_fixed(steps: int, compute_completion: bool = True):

        return run_eval(
            steps, compute_completion=compute_completion, _batcher=val_batcher
        )

    loss_lm_last = float("nan")

    best_path = os.path.join(args.out_dir, "best.pt")
    stop_flag = torch.tensor(0, device=dev, dtype=torch.int32)
    on.train()

    use_ema = bool(getattr(args, "ema", 1))
    ema_decay = float(getattr(args, "ema_decay", 0.999))
    ema_store_device = torch.device("cpu")
    ema_store_dtype = torch.float32

    ema_state = (
        {
            n: p.detach().to(device=ema_store_device, dtype=ema_store_dtype).clone()
            for n, p in _unwrap(on).named_parameters()
            if p.requires_grad
        }
        if use_ema
        else {}
    )

    def _ema_update():
        if not use_ema:
            return
        with torch.no_grad():
            for (n, p) in _unwrap(on).named_parameters():
                if not p.requires_grad:
                    continue
                ema_p = ema_state.get(n, None)
                if ema_p is None:
                    ema_state[n] = (
                        p.detach()
                        .to(device=ema_store_device, dtype=ema_store_dtype)
                        .clone()
                    )
                else:
                    src = p.detach().to(device=ema_store_device, dtype=ema_store_dtype)
                    ema_p.mul_(ema_decay).add_(src, alpha=(1.0 - ema_decay))

    def _handle_term(signame):
        try:
            _cuda_cleanup()
            with torch.inference_mode():
                atomic_save_ckpt(
                    step,
                    args.out_dir,
                    on,
                    opt,
                    sched,
                    args=args,
                    epoch=epoch,
                    batcher=batcher,
                    keep_last=2,
                    save_opt_every=None,
                    save_dtype=torch.float16,
                    save_rng=True,
                    runtime_knobs=knobs,
                    best_val=best_val,
                    no_improve=no_improve,
                )
            _cuda_cleanup()
        finally:
            os._exit(0)

    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, lambda *_, s=_sig: _handle_term(s.name))
        except Exception:
            pass

    accum = max(1, int(getattr(args, "grad_accum", 1)))
    empty_sup_batches = 0
    total_micro_steps = int(args.steps_per_epoch) * int(args.epochs)
    total_opt_steps = (total_micro_steps + accum - 1) // accum
    opt_step = int(step // accum)
    t_win0 = time.time()

    completion_metrics_window: list = []
    recent_train_nll = float("nan")
    recent_train_top1_all = float("nan")
    while epoch < args.epochs:
        epoch += 1
        if hasattr(batcher, "set_epoch"):
            batcher.set_epoch(epoch)
        added = ensure_optimizer_has_trainable_params(
            opt,
            _unwrap(on),
            args.weight_decay,
            tie_by_storage=bool(int(getattr(args, "tie_by_storage", 1))),
        )
        if is_master and added:
            log(f"[opt] added {added} newly-trainable params to optimizer")
        if added:

            sched = _build_lr_scheduler(
                opt,
                args,
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                accum_opt=accum,
                step_micro=int(step),
            )

        visited_epoch_local.zero_()


        nll_win, tok_win, correct, ntok = 0.0, 0, 0.0, 0
        train_obj_win = 0.0
        loss_last = float("nan")

        walk_tok_align_loss_win, walk_tok_align_loss_count_win = 0.0, 0
        epoch_nll, epoch_tok = 0.0, 0
        epoch_train_obj = 0.0

        mask_id_int = int(MASK_ID)

        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0

        _t_batch, _t_fwd, _t_loss, _t_bwd = 0.0, 0.0, 0.0, 0.0
        _t_step_start = time.time()

        for _ in range(args.steps_per_epoch):
            core = _unwrap(on)
            head = core.out

            _t0 = time.time()
            batch = batcher.next_batch()
            _t_batch += time.time() - _t0
            step += 1
            with torch.no_grad():

                ids_flat = batch.input_ids.view(-1)
                valid_mask = (ids_flat >= 0) & (ids_flat < Ntot_full)
                if valid_mask.any():
                    valid_ids = ids_flat[valid_mask]

                    visited_epoch_local.scatter_(0, valid_ids, 1)

            dec_in, Tgt_used, levels, pos2simp, orients = PLI(batch)
            target_levels = batch.levels[:, 1:].contiguous().to(device=dec_in.device)

            pad_id = CFG.label_pad_id

            Tgt_ar = Tgt_used.reshape(-1)

            core = _unwrap(on)
            _t0 = time.time()
            with autocast(
                device_type=("cuda" if dev.type == "cuda" else "cpu"),
                dtype=(
                    torch.bfloat16
                    if use_bf16
                    else (torch.float16 if use_fp16_amp else torch.float32)
                ),
                enabled=((use_bf16 or use_fp16_amp) and dev.type == "cuda"),
            ):
                z = core.bridge.forward_inputs(
                    dec_in,
                    levels=levels,
                    orients=orients,
                    tok_emb_override=None,
                )
                h_seq = core.decoder(
                    z,
                    src_key_padding_mask=None,
                )

                torch.cuda.synchronize() if dev.type == "cuda" else None
                _t_fwd += time.time() - _t0

                h_fused = h_seq
                Hflat = h_fused.reshape(-1, h_fused.size(-1))
                pad_id = CFG.label_pad_id

                Tgt_full = Tgt_used
                Tgt_full = Tgt_full.masked_fill(Tgt_full.eq(MASK_ID), CFG.label_pad_id)
                if not is_sgns_objective:
                    Tgt_full = _apply_causal_level_restriction(Tgt_full, target_levels)

                Tgt_ar = Tgt_full.reshape(-1)

                loss = torch.zeros((), device=dev, dtype=h_fused.dtype)


                y_flat = Tgt_full.reshape(-1)
                H_flat = h_fused.reshape(-1, h_fused.size(-1))
                valid_lm = y_flat.ne(int(CFG.label_pad_id)) & y_flat.ne(mask_id_int)
                if is_sgns_objective and sgns_levels_filter:
                    center_levels = levels.reshape(-1)
                    allowed = torch.zeros_like(valid_lm)
                    for level in sgns_levels_filter:
                        allowed |= center_levels.eq(level)
                    valid_lm &= allowed & dec_in.reshape(-1).ne(mask_id_int)
                if train_exclude_val_split and val_split_mod > 1:
                    if val_split_unit == "target":
                        valid_lm = valid_lm & (~_gid_in_val_split_t(y_flat))
                    else:
                        valid_lm = valid_lm & (
                            ~_seq_mask_flat(
                                batch.input_ids.to(device=y_flat.device),
                                int(y_flat.numel()),
                            )
                        )
                if test_split_idx >= 0:
                    valid_lm &= ~_seq_mask_flat(batch.input_ids.to(device=y_flat.device),
                                                int(y_flat.numel()), test_split_idx)
                if not bool(valid_lm.any()):
                    empty_sup_batches += 1
                    if empty_sup_batches <= 5 or empty_sup_batches % 100 == 0:
                        log(
                            f"[warn] empty supervised batch (count={empty_sup_batches}); skipping update"
                        )
                    if (step - 1) % accum == 0:
                        opt.zero_grad(set_to_none=True)
                    continue

                Hf_lm = H_flat[valid_lm]
                y_lm = y_flat[valid_lm]

                _lvls_sup = target_levels.reshape(-1).to(device=Hf_lm.device)[valid_lm]
                _chunk = int(getattr(args, "exact_vocab_chunk", 100000))
                if is_sgns_objective:
                    flat_positions = valid_lm.nonzero(as_tuple=False).squeeze(1)
                    T_seq = Tgt_full.size(1)
                    sup_b = (flat_positions // T_seq).to(dev)
                    sup_t = (flat_positions % T_seq).to(dev)
                    loss = sgns_loss(
                        Hf_lm,
                        sup_b,
                        sup_t,
                        batch.input_ids.to(dev),
                        core,
                        core.k_bounds,
                        window=int(getattr(args, "sgns_window", 5)),
                        n_neg=int(getattr(args, "sgns_negatives", 10)),
                        negative_scope=str(
                            getattr(args, "sgns_negative_scope", "center_level")
                        ),
                        input_levels=batch.levels.to(dev),
                        allowed_center_levels=sgns_levels_filter,
                        center_level_weights=sgns_level_weights,
                        reduction=args.sgns_reduction,
                        same_level_context=bool(
                            int(getattr(args, "sgns_same_level_context", 0))
                        ),
                    )
                elif use_all_levels_causal:
                    loss, _ = _all_level_ce(core, Hf_lm, y_lm, chunk_size=_chunk)
                else:
                    loss, _ = _weighted_target_level_ce(
                        core,
                        Hf_lm,
                        y_lm,
                        int(args.causal_target_level),
                        chunk_size=_chunk,
                    )

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Non-finite loss detected. Reduce LR or disable aux losses."
                    )

                walk_tok_w = float(
                    getattr(
                        args,
                        "walk_tok_align_weight_effective",
                        getattr(args, "walk_tok_align_weight", 0.0),
                    )
                )

                if walk_tok_w > 0.0:
                    _levels_raw = str(
                        getattr(args, "walk_tok_align_levels", "") or ""
                    ).strip()
                    _levels_filter = None
                    if _levels_raw:
                        _levels_filter = [
                            int(x) for x in _levels_raw.split(",") if x.strip()
                        ]
                    l_walk_tok = walk_token_alignment_loss(
                        h_fused,
                        dec_in,
                        levels,
                        core,
                        core.k_bounds,
                        levels_filter=_levels_filter,
                        max_tokens=int(
                            getattr(args, "walk_tok_align_max_tokens", 8192)
                        ),
                        detach_target=bool(
                            int(getattr(args, "walk_tok_align_detach_target", 1))
                        ),
                        position_mask=valid_lm,
                    )
                    if l_walk_tok is not None:
                        loss += walk_tok_w * l_walk_tok
                        walk_tok_align_loss_win += float(l_walk_tok.detach().item())
                        walk_tok_align_loss_count_win += 1

            completion_metrics_current = None

            if (not is_sgns_objective) and (step % args.log_every) == 0:

                completion_metrics_current = completion_metrics_extended(
                    core,
                    head,
                    batch=batch,
                    batcher=batcher,
                    device=dev,
                    max_scan=500,
                    split_mod=val_split_mod,
                    split_idx=val_split_idx,
                    split_mode=("val" if val_split_mod > 1 else "all"),
                    split_unit=val_split_unit,
                    sample_div=completion_sample_div,
                    sample_mod=completion_sample_mod,
                    level_ranges=k_bounds,
                )

                completion_metrics_window.append(completion_metrics_current)

                completion_window_size = int(
                    getattr(args, "completion_window_size", 10)
                )
                while len(completion_metrics_window) > completion_window_size:
                    completion_metrics_window.pop(0)



            completion_acc_in = float("nan")
            completion_acc_all = float("nan")
            completion_cov = float("nan")
            completion_cand_mean = float("nan")
            completion_cand_median = float("nan")
            if completion_metrics_current is not None:
                _disp = (
                    CompletionMetrics.aggregate(completion_metrics_window)
                    if completion_metrics_window
                    else completion_metrics_current
                )
                completion_acc_in = _disp.top1_acc_in
                completion_acc_all = _disp.top1_acc_all
                completion_cov = _disp.coverage
                completion_cand_mean = _disp.cand_mean
                completion_cand_median = _disp.cand_median
                if is_master:

                    init_seq_gids = dec_in[0].detach().to("cpu").to(torch.long).numpy()
                    init_seq_gids = init_seq_gids[init_seq_gids != MASK_ID]

                    seq = generate_completion(
                        core,
                        head,
                        batcher,
                        offs_all=offs_all,
                        init_seq_gids=init_seq_gids,
                        max_steps=10,
                        device=dev,
                        offs_starts_t=offs_starts_t,
                    )
                    log(
                        f"[gen] {seq[:min(len(seq), 32)].tolist()} ... (len={len(seq)})"
                    )

            if bool(valid_lm.any()):
                if (step % accum) == 1:
                    opt.zero_grad(set_to_none=True)
                cm = (
                    on.no_sync()
                    if (isinstance(on, DDP) and ((step % accum) != 0))
                    else nullcontext()
                )
                with cm:
                    if use_fp16_amp:
                        scaler.scale(loss / accum).backward()
                    else:
                        (loss / accum).backward()
            if (step % accum) == 0:
                grads = [
                    p for p in on.parameters() if p.requires_grad and p.grad is not None
                ]
                if grads:
                    if use_fp16_amp:
                        scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(grads, max_grad_norm)

                    if use_fp16_amp:
                        scaler.step(opt)
                        scaler.update()
                    else:
                        opt.step()
                    opt.zero_grad(set_to_none=True)
                    _ema_update()
                    sched.step()
                    opt_step += 1

            with torch.no_grad():
                pad_id = CFG.label_pad_id

                ycount_gpu = (Tgt_ar.ne(pad_id) & Tgt_ar.ne(mask_id_int)).sum()
                if train_exclude_val_split and val_split_mod > 1:
                    ycount_gpu = valid_lm.sum()
                loss_lm_scalar = loss

                ycount = int(ycount_gpu.item())
                loss_last = float(loss.item())
                train_obj_win += loss_last * ycount
                tok_win += ycount
                epoch_tok += ycount
                epoch_train_obj += loss_last * ycount

            if (
                (not is_sgns_objective)
                and is_master
                and (step % args.log_every) == 0
            ):
                was_training = on.training
                on.eval()

                prefix = dec_in[0].detach()
                prefix_lv = levels[0].detach()

                gen = prefix.numel()
                seq_ar, _ = sample_autoregressive(
                    on,
                    prefix,
                    prefix_lv,
                    max_len=int(prefix.numel() + gen),
                    temperature=1.0,
                    top_p=0.9,
                    constrain=True,
                    offs_starts_t=offs_starts_t,
                    n_k_t=n_k_t,
                    mask_id=MASK_ID,
                    walker=batcher,
                )
                log("ar_sample_len:", seq_ar.numel())
                if was_training:
                    on.train()



            if step % args.log_every == 0:

                if dist.is_available() and dist.is_initialized():
                    t = torch.tensor(
                        [
                            nll_win,
                            tok_win,
                            correct,
                            ntok,
                            train_obj_win,
                            epoch_nll,
                            epoch_tok,
                        ],
                        device=dev,
                        dtype=torch.float64,
                    )
                    dist.all_reduce(t, op=dist.ReduceOp.SUM)
                    (
                        nll_win_g,
                        tok_win_g,
                        correct_g,
                        ntok_g,
                        train_obj_win_g,
                        epoch_nll_g,
                        epoch_tok_g,
                    ) = t.tolist()
                else:
                    nll_win_g, tok_win_g, correct_g, ntok_g, train_obj_win_g = (
                        nll_win,
                        tok_win,
                        correct,
                        ntok,
                        train_obj_win,
                    )
                    epoch_nll_g, epoch_tok_g = epoch_nll, epoch_tok

                if is_master:
                    adapt_ppl = (
                        math.exp(min(20.0, nll_win_g / max(1.0, tok_win_g)))
                        if tok_win_g > 0
                        else float("inf")
                    )
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    dt_win = time.time() - t_win0
                    log(
                        f"... dt_win={dt_win:.1f}s dt/step={dt_win/args.log_every:.3f}s"
                    )
                    log(
                        f"... [timing] batch={_t_batch:.1f}s fwd={_t_fwd:.1f}s (per step: batch={_t_batch/args.log_every:.3f}s fwd={_t_fwd/args.log_every:.3f}s)"
                    )
                    _t_batch, _t_fwd, _t_loss, _t_bwd = 0.0, 0.0, 0.0, 0.0
                    t_win0 = time.time()

                    train_obj_avg = train_obj_win_g / max(1.0, tok_win_g)
                    if is_sgns_objective:
                        loss_parts = f"train_total_loss={train_obj_avg:.4f}"
                    else:
                        _ppl_step = math.exp(min(20.0, train_obj_avg))
                        loss_parts = f"nll={train_obj_avg:.4f}  ppl={_ppl_step:.2f}"
                    if walk_tok_align_loss_count_win > 0:
                        _wta_w_log = getattr(
                            args,
                            "walk_tok_align_weight_effective",
                            getattr(args, "walk_tok_align_weight", 0.0),
                        )
                        loss_parts += (
                            f" loss_walk_tok={walk_tok_align_loss_win/walk_tok_align_loss_count_win:.4f}"
                            f"(w={_wta_w_log},"
                            f"levels={getattr(args,'walk_tok_align_levels','') or 'all'})"
                        )

                    log(
                        f"step={step} "
                        f"tok_win={int(tok_win_g)} "
                        f"epoch_tok={int(epoch_tok_g)} "
                        f"{loss_parts} "
                    )

                    B = Tgt_full.size(0)
                    T_tgt = Tgt_full.size(1)
                    sup_per_seq = ycount / max(1, B)
                    sup_frac_eff = sup_per_seq / max(1, T_tgt)
                    if is_master and (step % args.log_every == 0):
                        if sup_frac_eff > 1.001:
                            log(
                                f"[warn] supervised fraction > 100%: "
                                f"ycount={ycount} B={B} T_tgt={T_tgt} "
                                f"sup_per_seq={sup_per_seq:.3f} sup_frac_eff={100.0*sup_frac_eff:.2f}%"
                            )
                    log(
                        f"... supervised {sup_per_seq:.1f}/{T_tgt} per seq "
                        f"({100.0 * sup_frac_eff:.1f}%)"
                    )
                    recent_train_nll = float(train_obj_avg)
                    line = (
                        f"step {step:7d}  epoch {epoch:3d}  tok_win {int(tok_win_g):7d}  "
                    )
                    if is_sgns_objective:
                        line += f"train_total_loss {train_obj_avg:.4f}"
                    else:
                        _step_ppl = math.exp(min(20.0, train_obj_avg))
                        line += f"nll {train_obj_avg:.4f}  ppl {_step_ppl:.2f}"

                    if math.isfinite(completion_cov):
                        line += (
                            f"  compl_acc_in {100.0*completion_acc_in:4.2f}%"
                            f"  compl_acc_all {100.0*completion_acc_all:4.2f}%"
                            f"  cov {100.0*completion_cov:4.2f}%"
                        )
                        if math.isfinite(completion_cand_mean):
                            line += f"  cand_sz {completion_cand_mean:.1f}/{completion_cand_median:.0f}"

                    log(line)
                    if math.isfinite(completion_acc_all):
                        recent_train_top1_all = float(completion_acc_all)

                    if (
                        completion_metrics_current is not None
                        and completion_metrics_current.n_covered > 0
                    ):

                        nc_step = completion_metrics_current.n_covered
                        log(
                            f"[compl] per-step (n={nc_step}): "
                            f"top1 {100*completion_metrics_current.top1_acc_in:.2f}% "
                            f"top3 {100*completion_metrics_current.top3_acc_in:.2f}% "
                            f"top5 {100*completion_metrics_current.top5_acc_in:.2f}%"
                        )

                        level_parts = []
                        for k in sorted(
                            completion_metrics_current.per_level_top1_acc.keys()
                        ):
                            t1 = completion_metrics_current.per_level_top1_acc.get(k, 0)
                            t3 = completion_metrics_current.per_level_top3_acc.get(k, 0)
                            nc = completion_metrics_current.per_level_n_covered.get(
                                k, 0
                            )
                            level_parts.append(
                                f"k{k}:{100*t1:.1f}/{100*t3:.1f}%(n={nc})"
                            )
                        if level_parts:
                            log(f"[compl] per-level (top1/3): " + " ".join(level_parts))

                nll_win, tok_win, correct, ntok = 0.0, 0, 0.0, 0
                train_obj_win = 0.0
                walk_tok_align_loss_win, walk_tok_align_loss_count_win = 0.0, 0

                if is_master:

                    stats = batcher.pop_stats()

                    ts = stats["trans"]
                    lvl = stats["level_share"]

                    move_keys = ["move", "reset", "flip", "deadend"]
                    tot_moves = max(1, sum(ts.get(k, 0) for k in move_keys))

                    log_line = (
                        "[walk] trans "
                        f"move:{ts.get('move',0)} ({100*ts.get('move',0)/tot_moves:.1f}%) "
                        f"reset:{ts.get('reset',0)} ({100*ts.get('reset',0)/tot_moves:.1f}%) "
                        f"flip:{ts.get('flip',0)} ({100*ts.get('flip',0)/tot_moves:.1f}%) "
                        f"deadend:{ts.get('deadend',0)} ({100*ts.get('deadend',0)/tot_moves:.1f}%) "
                        f"levels={','.join(f'{p*100:.1f}%' for p in lvl)} "
                    )
                    log(log_line)

            if (step % args.ckpt_interval) == 0:

                def _bytes_free(path: str) -> Optional[int]:
                    try:
                        s = os.statvfs(path)
                        return s.f_bavail * s.f_frsize
                    except (AttributeError, OSError):
                        pass

                    try:
                        import shutil

                        return shutil.disk_usage(path).free
                    except Exception:
                        return None

                if dist.is_initialized():
                    _barrier_local(dev, local_rank)
                if is_master:
                    free = _bytes_free(args.out_dir)
                    if free is not None and free < (5 << 30):
                        log("[checkpoint warning] low free space; skipping step ckpt")
                    else:
                        _cuda_cleanup()
                        with torch.inference_mode(), _EMASwap():
                            atomic_save_ckpt(
                                step,
                                args.out_dir,
                                on,
                                opt,
                                sched,
                                args=args,
                                epoch=epoch,
                                batcher=batcher,
                                keep_last=2,
                                save_opt_every=1000,
                                save_dtype=torch.float16,
                                save_rng=True,
                                runtime_knobs=knobs,
                                best_val=best_val,
                                no_improve=no_improve,
                            )
                        _cuda_cleanup()
                if dist.is_initialized():
                    _barrier_local(dev, local_rank)

        epoch_nll_g, epoch_tok_g, _ = ddp_allreduce_sums(epoch_nll, epoch_tok, 0.0, dev)
        epoch_train_obj_g, _, _ = ddp_allreduce_sums(epoch_train_obj, 0.0, 0.0, dev)
        if is_master:
            epoch_ppl = (
                math.exp(min(20.0, epoch_nll_g / max(1.0, epoch_tok_g)))
                if epoch_tok_g > 0
                else float("inf")
            )
            epoch_train_obj_avg = epoch_train_obj_g / max(1.0, epoch_tok_g)

            epoch_lm_avg = epoch_nll_g / max(1.0, epoch_tok_g)

            if is_sgns_objective:
                log(
                    f"[epoch {epoch:3d} summary] tok {int(epoch_tok_g)}  "
                    f"train_total_loss {epoch_train_obj_avg:.4f}"
                )
            else:
                _epoch_ppl = math.exp(min(20.0, epoch_train_obj_avg))
                log(
                    f"[epoch {epoch:3d} summary] tok {int(epoch_tok_g)}  "
                    f"nll {epoch_train_obj_avg:.4f}  ppl {_epoch_ppl:.2f}"
                )

            epoch_nll, epoch_tok = 0.0, 0
            epoch_train_obj = 0.0
        if dist.is_initialized():
            _barrier_local(dev, local_rank)
        _cuda_cleanup()
        with torch.inference_mode():
            atomic_save_ckpt(
                step,
                args.out_dir,
                on,
                opt,
                sched,
                args=args,
                epoch=epoch,
                batcher=batcher,
                keep_last=2,
                save_opt_every=1000,
                save_dtype=torch.float16,
                save_rng=True,
                runtime_knobs=knobs,
                best_val=best_val,
                no_improve=no_improve,
            )
        _cuda_cleanup()

        if dist.is_initialized():
            dist.barrier()

        do_val = epoch % max(1, args.val_every_epochs) == 0

        if do_val and is_master:
            val_nll, val_m = run_eval_fixed(
                args.val_steps, compute_completion=(not is_sgns_objective)
            )
            if is_sgns_objective:
                log(f"[val  {epoch:3d}] val_total_loss={val_nll:.4f}")
            else:
                val_ppl = math.exp(min(20.0, val_nll))
                log(f"[val  {epoch:3d}] nll={val_nll:.4f}  ppl={val_ppl:.2f}")

            val_completion = val_m.get("completion", None)
            if val_completion is not None and val_completion.n_covered > 0:
                top1_constrained = float(val_completion.top1_acc_in)
                top1_nonconstrained = float(val_completion.top1_acc_all)
                log(
                    f"[val  {epoch:3d}] completion-acc: "
                    f"constrained_top1 {100*top1_constrained:.2f}% "
                    f"nonconstrained_top1 {100*top1_nonconstrained:.2f}% "
                    f"cov {100*val_completion.coverage:.2f}% "
                    f"n={val_completion.n_covered}/{val_completion.n_total}"
                )

                log(
                    f"[val  {epoch:3d}] completion: "
                    f"top1_all {100*val_completion.top1_acc_all:.2f}% "
                    f"top1_in {100*val_completion.top1_acc_in:.2f}% "
                    f"top3 {100*val_completion.top3_acc_in:.2f}% "
                    f"top5 {100*val_completion.top5_acc_in:.2f}% "
                    f"cov {100*val_completion.coverage:.2f}% "
                    f"n={val_completion.n_covered}/{val_completion.n_total}"
                )

                level_parts = []
                for k in sorted(val_completion.per_level_top1_acc.keys()):
                    t1 = val_completion.per_level_top1_acc.get(k, 0)
                    t3 = val_completion.per_level_top3_acc.get(k, 0)
                    t5 = val_completion.per_level_top5_acc.get(k, 0)
                    nc = val_completion.per_level_n_covered.get(k, 0)
                    level_parts.append(
                        f"k{k}:{100*t1:.1f}/{100*t3:.1f}/{100*t5:.1f}%(n={nc})"
                    )
                if level_parts:
                    log(
                        f"[val  {epoch:3d}] per-level (top1/3/5): "
                        + " ".join(level_parts)
                    )

            if math.isfinite(recent_train_nll):
                gap_nll = float(val_nll) - float(recent_train_nll)
                if is_sgns_objective:
                    log(
                        f"[val  {epoch:3d}] gap: total_loss(train->val) {gap_nll:+.4f}"
                    )
                elif (
                    val_completion is not None
                    and val_completion.n_covered > 0
                    and math.isfinite(recent_train_top1_all)
                ):
                    gap_top1 = float(recent_train_top1_all) - float(
                        val_completion.top1_acc_all
                    )
                    log(
                        f"[val  {epoch:3d}] gap: nll(train->val) {gap_nll:+.4f}  top1_all(train-val) {100.0*gap_top1:+.2f}%"
                    )
                else:
                    log(f"[val  {epoch:3d}] gap: nll(train->val) {gap_nll:+.4f}")

            early_stop_metric = (
                str(getattr(args, "early_stop_metric", "nll")).strip().lower()
            )
            if (
                early_stop_metric == "completion"
                and val_completion is not None
                and val_completion.n_covered > 0
            ):

                current_metric = val_completion.top1_acc_all

                if best_val == float("inf"):

                    best_val = 0.0
                thresh = best_val * (1.0 + args.min_delta_pct / 100.0)
                improved = current_metric > thresh
                if improved:
                    best_val = current_metric
            else:

                thresh = best_val * (1.0 - args.min_delta_pct / 100.0)
                improved = (val_nll < thresh) if best_val < float("inf") else True
                if improved:
                    best_val = val_nll

            if improved:
                is_best = True
                no_improve = 0
                try:
                    _cuda_cleanup()
                    with torch.inference_mode(), _EMASwap():
                        atomic_save_ckpt(
                            step,
                            args.out_dir,
                            on,
                            opt,
                            sched,
                            args=args,
                            epoch=epoch,
                            batcher=batcher,
                            keep_last=2,
                            save_opt_every=1000,
                            save_dtype=torch.float16,
                            save_rng=True,
                            runtime_knobs=knobs,
                            best_val=best_val,
                            no_improve=no_improve,
                        )


                        atomic_copy(
                            os.path.join(args.out_dir, f"ckpt_{step:07d}.pt"),
                            best_path,
                        )
                    _cuda_cleanup()
                    log(
                        f"[val  {epoch:3d}] improved. saved ckpt and updated best.pt"
                    )
                except Exception as e:
                    log(f"[checkpoint error] {type(e).__name__}: {e}")
            else:
                no_improve += 1
                is_best = False
                log(f"[val  {epoch:3d}] no improvement ({no_improve}/{args.patience})")

            if is_master and (step % args.log_every == 0):
                stats = batcher.peek_stats()
                lvl_share = np.array(stats["level_share"])
                target = np.full_like(lvl_share, 1.0 / len(lvl_share))
                eps = 1e-6
                inv = target / np.maximum(lvl_share, eps)
                inv = inv / inv.min()

                inv = np.power(inv, 1.25)

            if no_improve >= args.patience:
                log("early stop triggered")
                stop_flag.fill_(1)

        if dist.is_initialized():
            dist.barrier()
            flag = torch.tensor([int(stop_flag.item())], device=dev, dtype=torch.int32)
            dist.broadcast(flag, src=0)
            stop_flag.fill_(int(flag.item()))
        else:

            pass
        if dist.is_initialized():
            try:
                dist.all_reduce(visited_epoch_local, op=dist.ReduceOp.MAX)
            except Exception:
                pass

        if is_master:
            visited_cpu = visited_epoch_local.to("cpu")
            covered = int((visited_cpu > 0).sum().item())
            cov_pct = 100.0 * covered / max(1, Ntot_full)

            parts = []
            K = max(0, len(offs_all) - 1)
            for k in range(K):
                a = int(offs_all[k])
                b = int(offs_all[k + 1])
                nk = max(0, b - a)
                if nk <= 0:
                    parts.append(f"k{k}:0/0(0.00%)")
                    continue
                covered_k = int((visited_cpu[a:b] > 0).sum().item())
                pct_k = 100.0 * covered_k / nk
                parts.append(f"k{k}:{covered_k}/{nk}({pct_k:.2f}%)")
            log(
                f"[coverage] epoch {epoch:3d} total {covered}/{Ntot_full} ({cov_pct:.2f}%) | "
                + " ".join(parts)
            )
        if int(stop_flag.item()) == 1:
            break
        if dist.is_initialized():
            dist.barrier()

    if dist.is_initialized():
        _barrier_local(dev, local_rank)
    _cuda_cleanup()
    with torch.inference_mode():
        atomic_save_ckpt(
            step,
            args.out_dir,
            on,
            opt,
            sched,
            args=args,
            epoch=epoch,
            batcher=batcher,
            keep_last=2,
            save_opt_every=1000,
            save_dtype=torch.float16,
            save_rng=True,
            runtime_knobs=knobs,
            best_val=best_val,
            no_improve=no_improve,
        )
    _cuda_cleanup()

    if is_master:
        import shutil

        src = os.path.join(args.out_dir, f"ckpt_{step:07d}.pt")
        shutil.copyfile(src, os.path.join(args.out_dir, "ckpt_final.pt"))

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
