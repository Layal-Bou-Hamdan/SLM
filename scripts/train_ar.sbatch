#!/usr/bin/env bash
set -euo pipefail
exec python scripts/train_fair_ar.py --dataset "${DATASET:?Set DATASET}" \
  --model "${MODEL:-slm}" --level "${LEVEL:?Set LEVEL to 1 or 2}" "$@"
