#!/usr/bin/env bash
set -euo pipefail
DATASET="${DATASET:?Set DATASET}"
ABLATION="${ABLATION:-full}"
case "$DATASET" in
  texas|cornell|wisconsin|scholp_contact_hs) SEQ=32; BTOK=512; SPE=500; BETA='0:1,1:0.1,2:0.1' ;;
  coauthor_cs) SEQ=80; BTOK=2048; SPE=2000; BETA='0:1,1:0.2,2:0.1' ;;
  coauthor_physics) SEQ=80; BTOK=2048; SPE=3000; BETA='0:1,1:0.15,2:0.1' ;;
  chameleon) SEQ=128; BTOK=2048; SPE=2000; BETA='0:1,1:0.1,2:0.01' ;;
  amazon_photo|cora_ca) SEQ=128; BTOK=2048; SPE=3000; BETA='0:1,1:0.1,2:0.02' ;;
  amazon_computers) SEQ=128; BTOK=2048; SPE=3000; BETA='0:1,1:0.05,2:0.01' ;;
  *) echo "Unknown dataset: $DATASET" >&2; exit 2 ;;
esac
ORIENT=1; BOUNDARY=1; WALK=hodge_signed; WALK_LEVELS=0,1,2
case "${ABLATION:?Set ablation name}" in
  full) : ;;
  orientation_embeddings) ORIENT=0 ;;
  boundary_operators) BOUNDARY=0 ;;
  hodge_vs_ordinary) WALK=ordinary_unsigned; WALK_LEVELS=0 ;;
  *) echo "Unknown ablation: $ABLATION" >&2; exit 2 ;;
esac

SGNS_LEVELS=0,1,2
if [[ "$ABLATION" != full || "$DATASET" == cora_ca || "$DATASET" == scholp_contact_hs ]]; then
  SGNS_LEVELS=0
fi
CKPT_SUBDIR="$ABLATION"
TC_DIR="out/$DATASET/split/train_complex_k0"
OUT_DIR="$TC_DIR/$CKPT_SUBDIR"
TRAIN_SEED=42
SEQ_LEN="${SEQ_LEN:-$SEQ}"
BATCH_TOKENS="${BATCH_TOKENS:-$BTOK}"
STEPS_PER_EPOCH="${STEPS_PER_EPOCH:-$SPE}"
EPOCHS="${EPOCHS:-100}"
PATIENCE="${PATIENCE:-10}"
LOG_EVERY=50
ARGS=(
  --data_dir              "${TC_DIR}"
  --out_dir               "${OUT_DIR}"
  --objective             sgns
  --seed                  "${TRAIN_SEED}"
  --kmax                  2
  --walk_levels           "${WALK_LEVELS}"
  --walk_type             "${WALK}"
  --use_top_cofaces       1
  --sgns_reduction        level_mean
  --hidden                256
  --dec_layers            6
  --dec_heads             8
  --weight_decay          0.01
  --lr_schedule           cosine
  --min_lr                0.00001
  --warmup_steps          100
  --max_grad_norm         1.0
  --ema                   0
  --early_stop_metric     nll
  --min_delta_pct         0
  --val_split_mod         10
  --val_split_idx         0
  --val_split_unit        sequence
  --use_orient            "${ORIENT}"
  --embed_dtype           fp32
  --sgns_window           10
  --sgns_negatives        10
  --sgns_negative_scope   center_level
  --sgns_separate_ctx     1
  --sgns_levels           "${SGNS_LEVELS}"
  --sgns_same_level_context 1
  --sgns_level_weights    "${BETA}"
  --walk_tok_align_weight 0.01
  --walk_tok_align_levels 0
  --epochs                "${EPOCHS}"
  --patience              "${PATIENCE}"
  --seq_len               "${SEQ_LEN}"
  --batch_tokens          "${BATCH_TOKENS}"
  --grad_accum            4
  --steps_per_epoch       "${STEPS_PER_EPOCH}"
  --grad_ckpt             1
  --log_every             "${LOG_EVERY}"
  --restart_prob          0.25
  --forbid_immediate_backtrack 1
  --k0_no_stay            1
  --batcher_workers       4
  --neighbor_cache_size   10000
  --train_exclude_val_split 1
  --runtime_checks        0
  --dropout               0.2
  --lr                    0.0003
  --use_boundary_emb      "${BOUNDARY}"
)

exec python -m src.slm_run "${ARGS[@]}"
