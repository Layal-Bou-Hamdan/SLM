"""
loss functions for SLM causal training.

Includes walk-token alignment losses.
"""
import torch
import torch.nn.functional as F
import warnings

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")


def sgns_loss(
    h_sup,
    sup_b,
    sup_t,
    input_ids,
    core,
    k_bounds,
    *,
    window: int = 5,
    n_neg: int = 10,
    negative_scope: str = "center_level",
    input_levels=None,
    allowed_center_levels=None,
    center_level_weights=None,
    same_level_context: bool = False,
    context_resamples: int = 8,
    reduction: str = "sample_weighted",
):
    """Skip-gram negative sampling loss over simplex walk tokens."""
    Ew = getattr(core, "sgns_context", None)
    if Ew is None:
        Ew = getattr(core.bridge, "tok", None)
    if Ew is None:
        return torch.zeros((), device=h_sup.device)

    E = Ew.weight
    device = E.device
    _B, T = input_ids.shape
    N = int(sup_b.shape[0])
    if N <= 0:
        return torch.zeros((), device=device)

    if input_levels is not None:
        input_levels = input_levels.to(device)
    center_lvls_for_weight = None
    if input_levels is not None:
        center_lvls_for_weight = input_levels[sup_b.to(device), sup_t.to(device)]
    if allowed_center_levels and input_levels is not None:
        center_lvls = center_lvls_for_weight
        keep = torch.zeros_like(center_lvls, dtype=torch.bool, device=device)
        for lvl in allowed_center_levels:
            keep |= center_lvls.eq(int(lvl))
        if not bool(keep.any()):
            return torch.zeros((), device=device)
        h_sup = h_sup[keep]
        sup_b = sup_b[keep]
        sup_t = sup_t[keep]
        center_lvls_for_weight = center_lvls_for_weight[keep]
        N = int(sup_b.shape[0])

    offsets = torch.randint(1, int(window) + 1, (N,), device=device)
    signs = torch.where(
        torch.rand(N, device=device) < 0.5,
        torch.ones(N, dtype=torch.long, device=device),
        -torch.ones(N, dtype=torch.long, device=device),
    )
    t_ctx = (sup_t.to(device) + signs * offsets).clamp(0, T - 1)
    valid = t_ctx.ne(sup_t.to(device))

    if same_level_context and input_levels is not None:
        sup_b_dev = sup_b.to(device)
        sup_t_dev = sup_t.to(device)
        center_lvls = input_levels[sup_b_dev, sup_t_dev]
        for _ in range(max(0, int(context_resamples))):
            ctx_lvls = input_levels[sup_b_dev, t_ctx]
            bad = (~valid) | ctx_lvls.ne(center_lvls)
            if not bool(bad.any()):
                break
            n_bad = int(bad.sum().item())
            offsets_bad = torch.randint(1, int(window) + 1, (n_bad,), device=device)
            signs_bad = torch.where(
                torch.rand(n_bad, device=device) < 0.5,
                torch.ones(n_bad, dtype=torch.long, device=device),
                -torch.ones(n_bad, dtype=torch.long, device=device),
            )
            t_ctx[bad] = (sup_t_dev[bad] + signs_bad * offsets_bad).clamp(0, T - 1)
            valid = t_ctx.ne(sup_t_dev)
        valid = valid & input_levels[sup_b_dev, t_ctx].eq(center_lvls)

    if not bool(valid.any()):
        return torch.zeros((), device=device)

    h = h_sup[valid].to(device=device, dtype=E.dtype)
    sup_b_v = sup_b[valid].to(device)
    sup_t_v = sup_t[valid].to(device)
    t_ctx_v = t_ctx[valid]
    Nv = int(h.size(0))

    center_ids = input_ids[sup_b_v, sup_t_v].to(device)
    ctx_ids = input_ids[sup_b_v, t_ctx_v].to(device)

    e_pos = E[ctx_ids].to(dtype=h.dtype)
    pos_loss = -F.logsigmoid((h * e_pos).sum(-1))

    scope = str(negative_scope or "center_level").strip().lower()
    n_neg = int(n_neg)
    if scope == "global":
        neg_ids = torch.randint(0, E.size(0), (Nv, n_neg), device=device)
    elif scope in ("center_level", "context_level"):
        ref_ids = center_ids if scope == "center_level" else ctx_ids
        neg_ids = torch.empty(Nv, n_neg, dtype=torch.long, device=device)
        filled = torch.zeros(Nv, dtype=torch.bool, device=device)
        for lo_k, hi_k in k_bounds:
            lo_k, hi_k = int(lo_k), int(hi_k)
            mask = (ref_ids >= lo_k) & (ref_ids < hi_k)
            n_k_pos = int(mask.sum().item())
            if n_k_pos <= 0:
                continue
            neg_ids[mask] = (
                torch.randint(0, hi_k - lo_k, (n_k_pos, n_neg), device=device) + lo_k
            )
            filled[mask] = True
        if not bool(filled.all()):
            neg_ids[~filled] = torch.randint(
                0, E.size(0), (int((~filled).sum().item()), n_neg), device=device
            )
    else:
        raise ValueError(f"unknown SGNS negative_scope={negative_scope!r}")

    e_neg = E[neg_ids.reshape(-1)].reshape(Nv, n_neg, -1).to(dtype=h.dtype)
    neg_loss = -F.logsigmoid(-(h.unsqueeze(1) * e_neg).sum(-1)).sum(-1)
    loss_vec = pos_loss + neg_loss

    if reduction == "level_mean":
        if center_lvls_for_weight is None:
            raise ValueError("level_mean SGNS requires input_levels")
        lv_v = center_lvls_for_weight[valid].to(device)
        weights = center_level_weights or {}
        return sum(
            float(weights.get(int(lvl), 1.0)) * loss_vec[lv_v.eq(lvl)].float().mean()
            for lvl in lv_v.unique()
        )
    if reduction != "sample_weighted":
        raise ValueError(f"unknown SGNS reduction={reduction!r}")

    if center_level_weights and center_lvls_for_weight is not None:
        lv_v = center_lvls_for_weight[valid].to(device)
        w = torch.ones_like(loss_vec, dtype=torch.float32, device=device)
        for lvl, weight in center_level_weights.items():
            w = torch.where(lv_v.eq(int(lvl)), torch.full_like(w, float(weight)), w)
        return (loss_vec.float() * w).sum() / w.sum().clamp_min(1.0)

    return loss_vec.mean()


def walk_token_alignment_loss(
    h_seq,
    input_ids,
    levels,
    core,
    k_bounds,
    *,
    levels_filter=None,
    max_tokens: int = 8192,
    detach_target: bool = True,
    position_mask=None,
):
    """
    Align contextual walk hidden states with their static token embeddings.

    This keeps decoder-pooled walk embeddings dot/cosine calibrated to the
    token-embedding geometry instead of letting contextual states drift into a
    representation that only a nonlinear pair scorer can decode.
    """
    Ew = getattr(core.bridge, "tok", None)
    if Ew is None:
        return None

    E = Ew.weight
    device = h_seq.device
    B, T, H = h_seq.shape
    h_flat = h_seq.reshape(B * T, H)
    ids_flat = input_ids.reshape(-1).to(device)
    lvl_flat = levels.reshape(-1).to(device)

    valid = torch.zeros_like(ids_flat, dtype=torch.bool, device=device)
    wanted = None
    if levels_filter is not None:
        wanted = {int(k) for k in levels_filter}

    for k, (lo, hi) in enumerate(k_bounds):
        if wanted is not None and k not in wanted:
            continue
        valid |= (lvl_flat == int(k)) & (ids_flat >= int(lo)) & (ids_flat < int(hi))

    if position_mask is not None:
        valid &= position_mask.reshape(-1).to(device=device, dtype=torch.bool)

    if not bool(valid.any()):
        return None

    idx = valid.nonzero(as_tuple=False).flatten()
    max_tokens = int(max_tokens)
    if max_tokens > 0 and idx.numel() > max_tokens:
        perm = torch.randperm(idx.numel(), device=device)[:max_tokens]
        idx = idx[perm]

    h = h_flat[idx].float()
    e = E[ids_flat[idx].long()].float()
    if detach_target:
        e = e.detach()

    h = F.normalize(h, dim=1)
    e = F.normalize(e, dim=1)
    return (1.0 - (h * e).sum(dim=1)).mean()
