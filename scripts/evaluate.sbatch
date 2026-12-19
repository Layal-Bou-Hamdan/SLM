#!/usr/bin/env bash
set -euo pipefail
data="out/${DATASET:?Set DATASET}"
variant="${ABLATION:-full}"
tc="$data/split/train_complex_k0"
args=(--data_dir "$data" --split_dir "$data/split" --train_complex_dir "$tc"
      --ckpt "$tc/$variant/sgns/best.pt" --levels 0 --no_feat --skip_ar
      --skip_mixedwalk --seed 42 --n_seeds 10)
if [[ "$variant" != full ]]; then
  args+=(--skip_gae --skip_node2vec --skip_s2v)
fi
case "${TASK:?Set TASK to lp, nc or upper}" in
  lp) exec python eval/eval_link_prediction.py "${args[@]}" --results_tag "$variant" "$@" ;;
  nc) exec python eval/eval_node_classification.py --output_dir "$data/nc/$variant" "${args[@]}" "$@" ;;
  upper)
    level="${LEVEL:?Set LEVEL to 1 or 2}"
    exec python eval/eval_upper_incidence_gap.py --dataset "$DATASET" \
      --data_dir "$data/split/train_complex_k$level" --level "$level" \
      --alpha 0.001 --oriented 1 --seed 42 --restart_prob 0.25 --device cpu \
      --csv_out "$data/upper_k$level.csv" "$@" ;;
  *) echo "Unknown task: $TASK" >&2; exit 2 ;;
esac
