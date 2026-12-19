#!/usr/bin/env bash
set -euo pipefail
dataset=${1:?Supply a dataset name}
out="out/$dataset"
loader=""
case "$dataset" in
  texas|cornell|wisconsin) loader=webkb; name=${dataset^} ;;
  chameleon) loader=wikipedia; name=chameleon ;;
  coauthor_cs) loader=coauthor; name=CS ;;
  coauthor_physics) loader=coauthor; name=Physics ;;
  amazon_photo) loader=amazon; name=Photo ;;
  amazon_computers) loader=amazon; name=Computers ;;
  cora_ca) python data/hypergraph_build_phase1.py cora "$out" --kmax 3 ;;
  scholp_contact_hs) python data/scholp_build_phase1.py contact-high-school "$out" --kmax 3 --log1p_degree ;;
  *) echo "Unknown dataset: $dataset" >&2; exit 2 ;;
esac
if [[ -n ${loader:-} ]]; then
  python data/tu_build_phase1.py "$name" "$out" --loader "$loader" --kmax 3
fi
for level in 0 1 2; do
  python data/prepare_splits.py --data_dir "$out" --target_level "$level" --mode multilevel --seed 42
done
