"""
Model architecture components for SLM.

Defines normalization layers, decoder blocks, and the GraphLMPretrainer used
by training and evaluation entry points.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:
    from torch._dynamo import disable as _dynamo_disable
except Exception:

    def _dynamo_disable(fn):
        return fn


import warnings

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")

from src.slm_utils import _check_idx


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):


        norm_x = torch.mean(x.pow(2), dim=-1, keepdim=True)
        return self.weight * x * torch.rsqrt(norm_x + self.eps)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, intermediate_size: int):
        super().__init__()
        self.w1 = nn.Linear(dim, intermediate_size, bias=False)
        self.w2 = nn.Linear(dim, intermediate_size, bias=False)
        self.w3 = nn.Linear(intermediate_size, dim, bias=False)

    def forward(self, x):

        return self.w3(F.silu(self.w1(x)) * self.w2(x))


def precompute_rope_freqs(dim: int, seq_len: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(seq_len)
    freqs = torch.outer(t, freqs).float()
    return torch.cos(freqs), torch.sin(freqs)


def apply_rotary_emb(x, cos, sin):


    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _gather_faces_from_csc(core, k, ids: torch.Tensor, device):
    indptr = getattr(core, f"_csc_indptr_k_{k}", None)
    idxs = getattr(core, f"_csc_indices_k_{k}", None)
    sgns = getattr(core, f"_csc_signs_k_{k}", None)
    if indptr is None or idxs is None or sgns is None:

        m = ids.numel()
        return (
            torch.empty(0, dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.float32, device=device),
            torch.empty(0, dtype=torch.long, device=device),
            torch.zeros(m, dtype=torch.long, device=device),
        )
    buf_dev = indptr.device
    cols = ids.to(buf_dev).long()
    starts = indptr.index_select(0, cols)
    ends = indptr.index_select(0, cols + 1)
    lens = ends - starts
    seg = torch.repeat_interleave(torch.arange(cols.numel(), device=buf_dev), lens)
    pos_idx = torch.cat([idxs[s:e] for s, e in zip(starts.tolist(), ends.tolist())]).to(
        device
    )
    pos_sgn = torch.cat([sgns[s:e] for s, e in zip(starts.tolist(), ends.tolist())]).to(
        device
    )
    seg = seg.to(device)
    return pos_idx, pos_sgn, seg, lens.to(device)


@torch.no_grad()
def _gather_cofaces_from_csr(core, k: int, ids: torch.Tensor, device):
    """
    Row-gather on B_{k+1} in CSR form: for each k-simplex id u (row),
    return its (k+1)-cofaces (column indices) and signs.

    Requires these cached attributes on `core`:
      _csr_indptr_k_{k}  : 1D LongTensor, shape [n_k + 1]
      _csr_indices_k_{k} : 1D LongTensor, shape [nnz]
      _csr_signs_k_{k}   : 1D Tensor (float or int), shape [nnz], values ±1

    Returns: (pos_idx, pos_sgn, seg, lens)
      pos_idx: [nnz] (k+1)-simplex indices in [0..n_{k+1}-1]
      pos_sgn: [nnz] signs in {±1} (float32 by default)
      seg    : [nnz] segment ids in [0..m-1]
      lens   : [m]   number of cofaces per row
    """
    indptr = getattr(core, f"_csr_indptr_k_{k}", None)
    idxs = getattr(core, f"_csr_indices_k_{k}", None)
    sgns = getattr(core, f"_csr_signs_k_{k}", None)

    m = ids.numel()
    if indptr is None or idxs is None or sgns is None:
        return (
            torch.empty(0, dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.float32, device=device),
            torch.empty(0, dtype=torch.long, device=device),
            torch.zeros(m, dtype=torch.long, device=device),
        )

    buf_dev = indptr.device
    rows = ids.to(buf_dev).long()
    starts = indptr.index_select(0, rows)
    ends = indptr.index_select(0, rows + 1)
    lens = ends - starts
    seg = torch.repeat_interleave(torch.arange(rows.numel(), device=buf_dev), lens)

    pos_idx = torch.cat([idxs[s:e] for s, e in zip(starts.tolist(), ends.tolist())]).to(
        device
    )
    pos_sgn = torch.cat([sgns[s:e] for s, e in zip(starts.tolist(), ends.tolist())]).to(
        device
    )
    seg = seg.to(device)
    return pos_idx, pos_sgn, seg, lens.to(device)


class SafeEmbedding(nn.Embedding):
    def forward(self, input):
        _check_idx(
            f"Embedding(num_embeddings={self.num_embeddings})",
            input,
            self.num_embeddings,
        )
        return super().forward(input)


def _face_k1_from_D1(D1):
    """Extract [n_edges, 2] boundary node indices from D_k1 (signed boundary matrix)."""
    D1c = abs(D1).tocsc()
    src = D1c.indices[D1c.indptr[:-1]]
    dst = D1c.indices[D1c.indptr[:-1] + 1]
    return np.stack([src, dst], axis=1).astype(np.int64)


def _face_k2_from_D2(D2):
    """Extract [n_tris, 3] boundary edge indices from D_k2 (signed boundary matrix)."""
    D2c = abs(D2).tocsc()
    e0 = D2c.indices[D2c.indptr[:-1]]
    e1 = D2c.indices[D2c.indptr[:-1] + 1]
    e2 = D2c.indices[D2c.indptr[:-1] + 2]
    return np.stack([e0, e1, e2], axis=1).astype(np.int64)


class TokenBridge(nn.Module):
    def __init__(
        self,
        hidden,
        vocab_size: int,
        kmax: int = 2,
        max_seq_len: int = 4096,
        use_pos: bool = True,
        dropout: float = 0.1,
        use_orient: bool = True,
        use_boundary_emb: bool = False,
        input_ln: bool = True,
    ):
        super().__init__()
        self.hidden = int(hidden)
        self.bridge_concat = False
        self.d_id = self.hidden
        self.input_ln = bool(input_ln)

        self.tok = (
            SafeEmbedding(int(vocab_size), self.hidden) if int(vocab_size) > 0 else None
        )
        if self.tok is not None:
            nn.init.normal_(self.tok.weight, mean=0.0, std=self.hidden**-0.5)


        self.use_boundary_emb = bool(use_boundary_emb)
        if self.use_boundary_emb:
            self.boundary_scale_k1 = nn.Parameter(torch.tensor(0.0))
            self.boundary_scale_k2 = nn.Parameter(torch.tensor(0.0))

        self.register_buffer("face_k1", None, persistent=True)
        self.register_buffer("face_k2", None, persistent=True)
        self.register_buffer("offs_k", None, persistent=True)

        self.level = SafeEmbedding(int(kmax) + 1, self.hidden)
        self.use_level = True
        nn.init.normal_(self.level.weight, mean=0.0, std=self.hidden**-0.5)

        self.use_orient = bool(use_orient)
        if self.use_orient:

            self.orient = SafeEmbedding(3, self.hidden)
            nn.init.normal_(self.orient.weight, mean=0.0, std=self.hidden**-0.5)

        self.use_pos = bool(use_pos)
        if self.use_pos:
            self.pos = nn.Embedding(int(max_seq_len), self.hidden)
            nn.init.normal_(self.pos.weight, mean=0.0, std=self.hidden**-0.5)

        self.ln = nn.LayerNorm(self.hidden, eps=1e-5, dtype=torch.float32)
        self.dropout = nn.Dropout(float(dropout))
        self.register_buffer(
            "k0_bounds", torch.tensor([0, 0], dtype=torch.long), persistent=False
        )

    def set_boundary_faces(
        self, face_k1: np.ndarray, face_k2: np.ndarray, offs_k: list
    ):
        """
        Register boundary face indices for hierarchical token embeddings.

        face_k1 : [n_edges,    2] — boundary node indices of each k=1 edge
        face_k2 : [n_triangles, 3] — boundary edge indices of each k=2 triangle
        offs_k  : [0, n0, n0+n1, n0+n1+n2] — global-id offsets per level
        """
        dev = next(self.parameters()).device
        self.face_k1 = torch.tensor(face_k1, dtype=torch.long, device=dev)
        self.face_k2 = torch.tensor(face_k2, dtype=torch.long, device=dev)
        self.offs_k = torch.tensor(offs_k, dtype=torch.long, device=dev)

    def _effective_emb_lookup(
        self, input_ids: torch.Tensor, levels: torch.Tensor
    ) -> torch.Tensor:
        """
        Look up token embeddings using hierarchical boundary construction.

        k=0 (nodes)   : emb[u]   = tok[u]
        k=1 (edges)   : emb[e]   = tok[offs_k1+e] + boundary_scale_k1 * mean(tok[u], tok[v])
        k=2 (triangles): emb[t]  = tok[offs_k2+t] + boundary_scale_k2
                                    * mean(eff_k1[e0], eff_k1[e1], eff_k1[e2])

        Gradient flows back through the scale parameters and boundary face embeddings,
        aligning the embedding geometry with the simplicial boundary structure B_k.
        """
        W = self.tok.weight
        offs_k1 = int(self.offs_k[1])
        offs_k2 = int(self.offs_k[2])
        n1 = self.face_k1.shape[0]
        n2 = self.face_k2.shape[0]

        node_w = W[:offs_k1]
        u = self.face_k1[:, 0]
        v = self.face_k1[:, 1]
        base_k1 = (node_w[u] + node_w[v]) * 0.5
        eff_k1 = W[offs_k1:offs_k2] + self.boundary_scale_k1 * base_k1

        e0 = self.face_k2[:, 0]
        e1 = self.face_k2[:, 1]
        e2 = self.face_k2[:, 2]
        base_k2 = (eff_k1[e0] + eff_k1[e1] + eff_k1[e2]) / 3.0
        eff_k2 = W[offs_k2 : offs_k2 + n2] + self.boundary_scale_k2 * base_k2

        B, T = input_ids.shape
        h = torch.empty(B, T, self.hidden, device=W.device, dtype=W.dtype)

        k0m = levels == 0
        k1m = levels == 1
        k2m = levels == 2
        om = ~(k0m | k1m | k2m)

        if k0m.any():
            h[k0m] = W[input_ids[k0m].clamp(0, offs_k1 - 1)]
        if k1m.any():
            eid = (input_ids[k1m] - offs_k1).clamp(0, n1 - 1)
            h[k1m] = eff_k1[eid]
        if k2m.any() and n2 > 0:
            tid = (input_ids[k2m] - offs_k2).clamp(0, n2 - 1)
            h[k2m] = eff_k2[tid]
        elif k2m.any():

            h[k2m] = W[input_ids[k2m].clamp(0, W.shape[0] - 1)]
        if om.any():
            h[om] = W[input_ids[om].clamp(0, W.shape[0] - 1)]

        return h

    def forward_inputs(self, input_ids, levels=None, orients=None, tok_emb_override=None):
        """Additive bridge: tok + level + orient + pos embeddings, optionally LayerNorm'd."""
        B, T = input_ids.shape

        if tok_emb_override is not None:
            h = tok_emb_override
        elif (
            self.use_boundary_emb
            and self.face_k1 is not None
            and levels is not None
        ):
            h = self._effective_emb_lookup(input_ids, levels)
        elif self.tok is not None:
            _check_idx("TokenBridge.tok", input_ids, self.tok.num_embeddings)
            h = self.tok(input_ids)
        else:
            h = torch.zeros(
                B, T, self.hidden, device=input_ids.device, dtype=self.ln.weight.dtype
            )

        if levels is not None and self.use_level:
            h = h + self.level(levels.clamp(0, self.level.num_embeddings - 1))

        if self.use_orient and (orients is not None):
            o = torch.zeros_like(orients, dtype=torch.long)
            o = o + (orients > 0).long() * 1 + (orients < 0).long() * 2
            h = h + self.orient(o)

        if self.use_pos:
            idx = torch.arange(T, device=input_ids.device)
            if idx.numel() > self.pos.num_embeddings:
                idx = idx.clamp_max(self.pos.num_embeddings - 1)
            h = h + self.pos(idx)[None, :, :]

        if self.input_ln:
            h = self.ln(h.float()).to(h.dtype)
        return self.dropout(h)


class ModernDecoderLayer(nn.Module):
    def __init__(self, hidden, heads, mlp_ratio, dropout):
        super().__init__()
        self.n_heads = heads
        self.head_dim = hidden // heads
        self.norm1 = RMSNorm(hidden)
        self.norm2 = RMSNorm(hidden)

        self.wq = nn.Linear(hidden, hidden, bias=False)
        self.wk = nn.Linear(hidden, hidden, bias=False)
        self.wv = nn.Linear(hidden, hidden, bias=False)
        self.wo = nn.Linear(hidden, hidden, bias=False)

        self.ffn = SwiGLU(hidden, int(hidden * mlp_ratio))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, cos, sin, mask=None, is_causal=False):

        h = self.norm1(x)
        q, k, v = self.wq(h), self.wk(h), self.wv(h)


        B, T, _ = x.shape
        q = q.view(B, T, self.n_heads, self.head_dim)
        k = k.view(B, T, self.n_heads, self.head_dim)
        v = v.view(B, T, self.n_heads, self.head_dim)

        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=mask,
            dropout_p=self.dropout.p if self.training else 0,
            is_causal=is_causal,
        )
        x = x + self.wo(attn_out.transpose(1, 2).reshape(B, T, -1))

        x = x + self.ffn(self.norm2(x))
        return x


class CausalDecoder(nn.Module):
    def __init__(
        self,
        hidden,
        layers,
        heads,
        mlp_ratio,
        dropout,
        *,
        use_ckpt=False,
        max_seq_len=4096,
    ):
        super().__init__()
        if hidden % heads != 0:
            raise ValueError(
                f"CausalDecoder: hidden ({hidden}) must be divisible by heads ({heads})"
            )
        if (hidden // heads) % 2 != 0:
            raise ValueError(
                f"CausalDecoder: head_dim ({hidden // heads}) must be even for RoPE"
            )
        self.layers = nn.ModuleList(
            [
                ModernDecoderLayer(hidden, heads, mlp_ratio, dropout)
                for _ in range(layers)
            ]
        )
        self.use_ckpt = use_ckpt

        head_dim = hidden // heads
        cos, sin = precompute_rope_freqs(head_dim, max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x, cos=None, sin=None, mask=None, src_key_padding_mask=None):

        T = x.size(1)
        if cos is None:

            max_len = self.rope_cos.size(0)
            if T > max_len:

                head_dim = self.rope_cos.size(1) * 2
                ext_cos, ext_sin = precompute_rope_freqs(head_dim, T)
                cos = (
                    ext_cos.to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(2)
                )
                sin = (
                    ext_sin.to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(2)
                )
            else:
                cos = self.rope_cos[:T].unsqueeze(0).unsqueeze(2)
                sin = self.rope_sin[:T].unsqueeze(0).unsqueeze(2)
        elif sin is None:
            sin = self.rope_sin[:T].unsqueeze(0).unsqueeze(2)
        if mask is None and src_key_padding_mask is not None:
            mask = src_key_padding_mask
        for layer in self.layers:
            if self.use_ckpt and self.training:
                x = checkpoint(layer, x, cos, sin, mask, True, use_reentrant=False)
            else:
                x = layer(x, cos, sin, mask=mask, is_causal=True)
        return x


class BiEncoder(nn.Module):
    def __init__(
        self,
        hidden,
        layers,
        heads,
        mlp_ratio,
        dropout,
        *,
        use_ckpt=False,
        max_seq_len=4096,
    ):
        super().__init__()
        if hidden % heads != 0:
            raise ValueError(
                f"BiEncoder: hidden ({hidden}) must be divisible by heads ({heads})"
            )
        if (hidden // heads) % 2 != 0:
            raise ValueError(
                f"BiEncoder: head_dim ({hidden // heads}) must be even for RoPE"
            )
        self.layers = nn.ModuleList(
            [
                ModernDecoderLayer(hidden, heads, mlp_ratio, dropout)
                for _ in range(layers)
            ]
        )
        self.use_ckpt = use_ckpt

        head_dim = hidden // heads
        cos, sin = precompute_rope_freqs(head_dim, max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x, cos=None, sin=None, src_key_padding_mask=None, **kwargs):


        T = x.size(1)
        if cos is None:

            max_len = self.rope_cos.size(0)
            if T > max_len:
                head_dim = self.rope_cos.size(1) * 2
                ext_cos, ext_sin = precompute_rope_freqs(head_dim, T)
                cos = (
                    ext_cos.to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(2)
                )
                sin = (
                    ext_sin.to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(2)
                )
            else:
                cos = self.rope_cos[:T].unsqueeze(0).unsqueeze(2)
                sin = self.rope_sin[:T].unsqueeze(0).unsqueeze(2)
        elif sin is None:
            sin = self.rope_sin[:T].unsqueeze(0).unsqueeze(2)
        for layer in self.layers:
            if self.use_ckpt and self.training:
                x = checkpoint(
                    layer, x, cos, sin, src_key_padding_mask, use_reentrant=False
                )
            else:
                x = layer(x, cos, sin, mask=src_key_padding_mask, is_causal=False)
        return x


class GRUDecoder(nn.Module):
    """Causal stacked GRU with the same hidden-state interface as CausalDecoder."""
    def __init__(self, hidden, layers, dropout):
        super().__init__()
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)

    def forward(self, x, src_key_padding_mask=None, **kwargs):
        if src_key_padding_mask is not None and bool(src_key_padding_mask.any()):
            raise ValueError("GRU training expects unpadded fixed-length walk sequences")
        return self.gru(x)[0]


class GraphLMPretrainer(nn.Module):
    def __init__(self, args, vocab_size: int, k_bounds, D_list):
        super().__init__()
        self.objective = args.objective
        self.sequence_model = getattr(args, "sequence_model", "slm")
        plain = self.sequence_model != "slm"
        if plain and (int(getattr(args, "use_orient", 1)) or
                      int(getattr(args, "use_boundary_emb", 0))):
            raise ValueError("Plain sequence baselines require use_orient=0 and use_boundary_emb=0")

        self.D_list = list(D_list)
        self.D_list_abs = [
            None if D is None else abs(D).tocsr().astype(np.float32)
            for D in self.D_list
        ]
        self.k_bounds = k_bounds
        self.kmax = len(k_bounds) - 1
        self.n_k = [int(hi - lo) for lo, hi in k_bounds]
        self.hidden = int(args.hidden)
        self.max_seq_len = args.seq_len
        self.vocab_size = int(vocab_size)

        self.bridge = TokenBridge(
            self.hidden,
            vocab_size=vocab_size,
            kmax=self.kmax,
            max_seq_len=args.seq_len,
            dropout=0.0,
            use_orient=bool(int(getattr(args, "use_orient", 1))),
            use_boundary_emb=bool(int(getattr(args, "use_boundary_emb", 0))),
            input_ln=bool(int(getattr(args, "bridge_input_ln", 1))),
        )
        self.sgns_separate_ctx = bool(int(getattr(args, "sgns_separate_ctx", 0)))
        self.sgns_context = None
        if self.sgns_separate_ctx and self.bridge.tok is not None:
            self.sgns_context = SafeEmbedding(int(vocab_size), self.bridge.d_id)
            nn.init.constant_(self.sgns_context.weight, 0.0)


        if bool(int(getattr(args, "use_boundary_emb", 0))):
            if len(D_list) >= 1 and D_list[0] is not None:
                face_k1 = _face_k1_from_D1(D_list[0])
                face_k2 = (
                    _face_k2_from_D2(D_list[1])
                    if len(D_list) >= 2 and D_list[1] is not None
                    else np.zeros((0, 3), dtype=np.int64)
                )
                offs_k = [0] + [int(lo) for lo, hi in k_bounds] + [int(k_bounds[-1][1])]

                cum = [0]
                for n in self.n_k:
                    cum.append(cum[-1] + n)
                self.bridge.set_boundary_faces(face_k1, face_k2, cum)

        self.decoder = (
            CausalDecoder(
                self.hidden,
                args.dec_layers,
                args.dec_heads,
                args.mlp_ratio,
                args.dropout,
                use_ckpt=bool(getattr(args, "grad_ckpt", 0)),
                max_seq_len=args.seq_len,
            )
            if self.objective == "causal"
            else BiEncoder(
                self.hidden,
                args.dec_layers,
                args.dec_heads,
                args.mlp_ratio,
                args.dropout,
                use_ckpt=bool(getattr(args, "grad_ckpt", 0)),
                max_seq_len=args.seq_len,
            )
        )
        if self.sequence_model == "gru":
            self.decoder = GRUDecoder(self.hidden, args.dec_layers, args.dropout)
        if plain:
            # Plain baselines receive token identity and position, without simplex metadata.
            self.bridge.use_level = False
            self.bridge.level.weight.requires_grad_(False)

        self.out = nn.Linear(self.hidden, vocab_size, bias=False)
        if bool(int(getattr(args, "tie_weights", 0))) and (self.bridge.tok is not None):
            if self.out.weight.shape == self.bridge.tok.weight.shape:
                self.out.weight = self.bridge.tok.weight

        K = len(self.D_list_abs)
        self.comp_proj = nn.ModuleList(
            [nn.Linear(self.hidden, self.hidden) for _ in range(K)]
        )
        self.comp_ln = nn.ModuleList([nn.LayerNorm(self.hidden) for _ in range(K)])


        self.decomp_heads = None
        self._build_decomp_cache()

    def forward(
        self, input_ids, levels, *, orients=None, return_logits: bool = False, **kw
    ):
        """
        Main forward pass supporting training loss and inference.

        Args:
            input_ids: [B, T] token indices
            levels: [B, T] level indices
            orients: [B, T] orientation values ({-1, 0, +1}). 0 or omit for k=0.
            return_logits: If True, return full [B, T, V] logits. Use only for
                           debugging or small-vocab datasets. If False (default),
                           return hidden states [B, T, H].
            **kw: Optional keyword arguments:
                - target: [B, T] target indices for training (returns loss)
                - src_key_padding_mask: padding mask

        Returns:
            If target provided: scalar loss (computed only on non-ignore positions)
            If return_logits=True: [B, T, V] logits
            Otherwise: [B, T, H] hidden states
        """

        x = self.bridge.forward_inputs(
            input_ids, levels=levels if self.sequence_model == "slm" else None,
            orients=orients if self.sequence_model == "slm" else None)

        src_kpm = kw.get("src_key_padding_mask", None)
        h = self.decoder(x, src_key_padding_mask=src_kpm)

        target_gid = kw.get("target", None)
        h_score = h
        if target_gid is not None:
            target_flat = target_gid.reshape(-1)
            h_flat = h_score.reshape(-1, h_score.size(-1))

            valid = (target_flat >= 0) & (target_flat < self.vocab_size)
            if not bool(valid.any()):
                return torch.zeros((), device=h.device, dtype=h.dtype)

            logits = self.out(h_flat[valid].to(self.out.weight.dtype)).float()
            return F.cross_entropy(logits, target_flat[valid].to(torch.long))

        if return_logits:

            return self.out(h_score)


        return h

    def _build_decomp_cache(self):
        """Build CSC (signed), CSR (signed), and CSC (abs) caches from self.D_list."""
        D_list = getattr(self, "D_list", None)
        if D_list is None:
            return
        self.D_csc_abs = []
        for k, D in enumerate(D_list):
            if D is None:
                self.D_csc_abs.append(None)
                continue

            Dc = D.tocsc()
            self.register_buffer(
                f"_csc_indptr_k_{k}",
                torch.from_numpy(Dc.indptr.copy()).long(),
                persistent=False,
            )
            self.register_buffer(
                f"_csc_indices_k_{k}",
                torch.from_numpy(Dc.indices.copy()).long(),
                persistent=False,
            )
            self.register_buffer(
                f"_csc_signs_k_{k}",
                torch.from_numpy(Dc.data.copy()).float(),
                persistent=False,
            )

            Dr = D.tocsr()
            self.register_buffer(
                f"_csr_indptr_k_{k}",
                torch.from_numpy(Dr.indptr.copy()).long(),
                persistent=False,
            )
            self.register_buffer(
                f"_csr_indices_k_{k}",
                torch.from_numpy(Dr.indices.copy()).long(),
                persistent=False,
            )
            self.register_buffer(
                f"_csr_signs_k_{k}",
                torch.from_numpy(Dr.data.copy()).float(),
                persistent=False,
            )

            self.D_csc_abs.append(abs(D).tocsc().astype(np.float32))
