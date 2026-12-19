"""
Argument parser definitions shared by SLM training entry points.

The parser centralizes data, optimization, architecture, walk-sampling,
objective, checkpointing, and evaluation options.
"""
from __future__ import annotations
import argparse


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()

    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--out_dir", type=str, default="out")
    ap.add_argument("--kmax", type=int, default=2)
    ap.add_argument("--seq_len", type=int, default=240)
    ap.add_argument("--batch_tokens", type=int, default=9000)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--steps_per_epoch", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument(
        "--root_coverage_scope", type=str, default="global", choices=["rank", "global"]
    )
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dec_layers", type=int, default=6)
    ap.add_argument("--dec_heads", type=int, default=8)
    ap.add_argument("--sequence_model", choices=["slm", "transformer", "gru"], default="slm",
                    help="Shared training loop: SLM bridge, plain Transformer, or stacked GRU.")
    ap.add_argument("--test_split_idx", type=int, default=-1,
                    help="Optional sequence hash bucket excluded from training in addition to validation.")
    ap.add_argument("--fixed_val_walks", type=int, default=0, choices=[0, 1],
                    help="Reset validation walk RNG for identical model-selection examples each epoch.")
    ap.add_argument("--mlp_ratio", type=float, default=4.0)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument(
        "--use_orient",
        type=int,
        default=1,
        help="Embed simplex orientation (±1) for k>=1. 0=off, 1=on (default).",
    )

    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument(
        "--lr_schedule", type=str, default="cosine", choices=["linear", "cosine"]
    )
    ap.add_argument("--min_lr", type=float, default=1e-5)

    ap.add_argument("--max_grad_norm", type=float, default=1.0)

    ap.add_argument("--disjoint_starts", type=int, default=1)
    ap.add_argument(
        "--restrict_walk",
        type=int,
        default=1,
        help="1 = random walks follow boundary/co-boundary neighbors; 0 = free random jumps (no topology restriction).",
    )

    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--ckpt_interval", type=int, default=1000)

    ap.add_argument(
        "--objective", type=str, default="sgns", choices=["causal", "sgns"]
    )
    ap.add_argument("--mlm_prob", type=float, default=0.25)
    ap.add_argument("--mask_id", type=int, default=-1)
    ap.add_argument(
        "--causal_target_level",
        type=int,
        default=-1,
        help="Restrict causal LM supervision to a single simplex level. "
        "-1 uses exact per-level losses over all levels, "
        "-2 auto-infers the target level from train_complex_k{level} "
        "or split_meta_k{level}.npz, and >=0 targets one level.",
    )
    ap.add_argument(
        "--causal_level_decay",
        type=float,
        default=0.0,
        help="When --causal_target_level >= 0, apply distance-decayed LM "
        "loss to neighboring simplex levels instead of masking them out. "
        "weight(k) = decay^|k-target|, so 0.5 gives [1,0.5,0.25]-style tapering.",
    )
    ap.add_argument(
        "--causal_init_out_from_tok",
        type=int,
        default=1,
        help="When init_from is set and objective=causal, copy tok.weight → out.weight "
        "so the output head starts from the SGNS-trained embedding space rather "
        "than random init. 1=enabled (default), 0=disabled.",
    )

    ap.add_argument("--val_every_epochs", type=int, default=1)
    ap.add_argument("--val_steps", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--min_delta_pct", type=float, default=0.5)
    ap.add_argument(
        "--early_stop_metric",
        type=str,
        default="nll",
        help="Metric for early stopping: 'nll' (lower is better) or 'completion' (higher is better)",
    )
    ap.add_argument(
        "--completion_window_size",
        type=int,
        default=10,
        help="Number of batches to aggregate for smoothed completion metrics reporting",
    )
    ap.add_argument("--runtime_checks", type=int, default=0)
    ap.add_argument("--sgns_window", type=int, default=5)
    ap.add_argument("--sgns_negatives", type=int, default=10)
    ap.add_argument(
        "--sgns_negative_scope",
        type=str,
        default="center_level",
        choices=["global", "center_level", "context_level"],
    )
    ap.add_argument("--sgns_separate_ctx", type=int, default=0, choices=[0, 1])
    ap.add_argument("--sgns_levels", type=str, default="")
    ap.add_argument("--sgns_level_weights", type=str, default="")
    ap.add_argument(
        "--sgns_reduction", default="sample_weighted",
        choices=["sample_weighted", "level_mean"],
        help="level_mean implements the paper's sum of beta_k times mean level-k losses; "
        "sample_weighted preserves the legacy pooled weighted mean.",
    )
    ap.add_argument("--sgns_same_level_context", type=int, default=0, choices=[0, 1])
    ap.add_argument("--validation_walk_type", default="", choices=["", "hodge_signed", "ordinary_unsigned"],
                    help="Optional fixed validation task for walk ablations; empty uses the training walk.")
    ap.add_argument(
        "--walk_type", default="hodge_signed",
        choices=["hodge_signed", "ordinary_unsigned"],
        help="hodge_signed uses the simplicial Hodge walk; ordinary_unsigned uses "
        "a uniform unsigned walk on the training graph at k=0 or the shared-face adjacency graph at k>0.",
    )

    ap.add_argument("--precompute_cols_to_rows", type=int, default=1)

    ap.add_argument("--tie_weights", type=int, default=1)
    ap.add_argument(
        "--init_from",
        type=str,
        default="",
        help="Load model weights only from this checkpoint (no optimizer/step restore).",
    )
    ap.add_argument(
        "--grad_ckpt",
        type=int,
        default=1,
        help="Enable gradient checkpointing to save memory (1=enabled, 0=disabled)",
    )
    ap.add_argument(
        "--embed_dtype", type=str, default="bf16", choices=["fp32", "bf16", "fp16"]
    )

    ap.add_argument("--exact_vocab_chunk", type=int, default=100000)

    ap.add_argument("--ema", type=int, default=1)
    ap.add_argument("--ema_decay", type=float, default=0.999)

    ap.add_argument(
        "--walk_tok_align_weight",
        type=float,
        default=0.0,
        help="Auxiliary weight aligning decoder walk hidden states to "
        "their static token embeddings via cosine loss. 0 disables.",
    )
    ap.add_argument(
        "--walk_tok_align_levels",
        type=str,
        default="",
        help="Comma-separated simplex levels for walk-token alignment, "
        "e.g. '0' or '0,1'. Empty = all valid levels.",
    )
    ap.add_argument(
        "--walk_tok_align_max_tokens",
        type=int,
        default=8192,
        help="Max walk positions sampled per batch for walk-token alignment.",
    )
    ap.add_argument(
        "--walk_tok_align_detach_target",
        type=int,
        default=1,
        choices=[0, 1],
        help="Detach token-embedding targets for walk-token alignment.",
    )
    ap.add_argument(
        "--walk_tok_align_scale_power",
        type=float,
        default=1.0,
        help="Power applied to the structural homophily proxy before scaling.",
    )

    ap.add_argument(
        "--bridge_input_ln",
        type=int,
        default=1,
        choices=[0, 1],
        help="Apply LayerNorm to TokenBridge output before the transformer. "
        "Default 1 preserves old checkpoints/runs. Set 0 to avoid "
        "double normalization with the transformer's RMSNorm pre-norm.",
    )

    ap.add_argument(
        "--use_boundary_emb",
        type=int,
        default=0,
        choices=[0, 1],
        help="If 1, construct k=1/k=2 token embeddings as residuals on top of "
        "boundary-aggregated face embeddings. Gradient flows through the "
        "boundary operator B_k, aligning embedding geometry with the "
        "simplicial complex structure.",
    )

    ap.add_argument(
        "--tie_by_storage",
        type=int,
        default=1,
        choices=[0, 1],
        help="When adding params post-init, treat params sharing storage as already present (1) or not (0).",
    )

    ap.add_argument(
        "--level_prob_floor",
        type=str,
        default="",
        help="JSON dict giving minimum fraction per level, e.g. '{\"1\":0.7}' "
        "ensures at least 70%% of walk roots start at k=1.",
    )
    ap.add_argument(
        "--walk_levels",
        type=str,
        default="",
        help="Comma-separated simplex levels allowed as random-walk roots, "
        "e.g. '0' for k0-only walks or '0,1'. Empty uses all available levels.",
    )

    ap.add_argument(
        "--lateral_steps",
        type=int,
        default=24,
        help="Max lateral steps during escape in the random-walk batcher.",
    )

    ap.add_argument(
        "--avoid_seq_revisit",
        type=int,
        default=1,
        choices=[0, 1],
        help="Avoid revisiting simplices already in the current sequence (1) or allow revisits (0).",
    )
    ap.add_argument(
        "--memory",
        type=int,
        default=4,
        help="Number of recent tokens the random walk remembers to avoid revisiting (only used when avoid_seq_revisit=1). "
        "memory=1 checks only the immediate previous token; memory=3 avoids the last 3 visited simplices.",
    )
    ap.add_argument(
        "--max_stay_frac",
        type=float,
        default=0.5,
        help="Max fraction of stay transitions allowed in a sequence (0.0-1.0). Sequences exceeding this are resampled.",
    )
    ap.add_argument(
        "--batcher_workers",
        type=int,
        default=16,
        help="Number of workers for parallel random walk generation (0=sequential).",
    )
    ap.add_argument(
        "--use_top_cofaces",
        type=int,
        default=1,
        choices=[0, 1],
    )
    ap.add_argument(
        "--within_frac",
        type=float,
        default=0.8,
        help="Fraction of transitions that are within-level (vs cross-level). Range (0, 1).",
    )
    ap.add_argument(
        "--cross_rate",
        type=float,
        default=0.05,
        help="Base rate for cross-level (up/down) transitions in the CTMC jump chain.",
    )
    ap.add_argument(
        "--revisit_decay",
        type=float,
        default=0.5,
        help="Probability of accepting a proposal that lands on a recently-visited node. "
        "0.0 = hard rejection, 1.0 = no penalty.",
    )
    ap.add_argument(
        "--restart_prob",
        type=float,
        default=0.0,
        help="PageRank-style restart probability per step (inserts reset token).",
    )
    ap.add_argument(
        "--forbid_immediate_backtrack",
        type=int,
        default=0,
        choices=[0, 1],
        help="Forbid immediate backtrack in edge lower-walk selection (1=yes, 0=no).",
    )
    ap.add_argument("--k0_no_stay", type=int, default=0, choices=[0, 1])
    ap.add_argument(
        "--enable_k2_extension",
        type=int,
        default=1,
        choices=[0, 1],
        help="Enable k=2 triangle extension walk (1=enabled, 0=disabled).",
    )

    ap.add_argument("--topo_cap", type=int, default=512)
    ap.add_argument("--rand_k", type=int, default=256)
    ap.add_argument("--max_cands", type=int, default=2048)

    ap.add_argument("--acc_every", type=int, default=200)

    ap.add_argument("--input_pad_id", type=int, default=-1)
    ap.add_argument(
        "--neighbor_cache_size",
        type=int,
        default=200000,
        help="Max cached gid entries for structural neighbor lookups in the batcher (0 disables).",
    )
    ap.add_argument("--cand_max_scan", type=int, default=256)
    ap.add_argument(
        "--same_level_k",
        type=int,
        default=256,
        help="Number of same-level candidates to add during constrained sampling.",
    )

    ap.add_argument(
        "--cand_aux_tokens",
        type=int,
        default=4096,
        help="Max supervised positions sampled per microstep for candidate-aux loss.",
    )
    ap.add_argument(
        "--cand_aux_max_cands",
        type=int,
        default=2048,
        help="Max candidates per position for candidate-aux loss.",
    )

    ap.add_argument(
        "--val_split_mod",
        type=int,
        default=10,
        help="If >1, assign each target gid to a split bucket via hash(gid) % val_split_mod.",
    )
    ap.add_argument(
        "--val_split_idx",
        type=int,
        default=0,
        help="Validation bucket index in [0, val_split_mod-1].",
    )
    ap.add_argument(
        "--val_split_unit",
        type=str,
        default="sequence",
        choices=["target", "sequence"],
        help="Split assignment unit: target gid (legacy) or sequence id (recommended).",
    )
    ap.add_argument(
        "--train_exclude_val_split",
        type=int,
        default=0,
        choices=[0, 1],
        help="If 1 and val_split_mod>1, exclude validation split targets from training LM loss.",
    )
    ap.add_argument(
        "--completion_sample_div",
        type=int,
        default=10,
        help="Deterministic completion subsampling budget: evaluate about n_valid/completion_sample_div positions per sequence.",
    )
    ap.add_argument(
        "--completion_sample_mod",
        type=int,
        default=1,
        help="Deterministic completion subsampling filter: keep positions with hash %% completion_sample_mod == 0 before budget cap.",
    )

    return ap


def parse_args(argv: list[str] | None = None):
    """Parse CLI args. Pass a list for testing, or None to use sys.argv."""
    return build_parser().parse_args(argv)
