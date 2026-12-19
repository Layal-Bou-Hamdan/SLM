#!/usr/bin/env bash
set -euo pipefail
case "${ABLATION:?Set ABLATION}" in
  boundary_operators|orientation_embeddings|hodge_vs_ordinary) exec bash scripts/train_sgns.sbatch ;;
  *) echo "Invalid ablation: $ABLATION" >&2; exit 2 ;;
esac
