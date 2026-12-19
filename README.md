# SLM — Simplicial Language Model

SLM learns representations of simplices from random walks on a simplicial complex.
The training code supports skip-gram with negative sampling (SGNS) and causal
next-simplex prediction. The autoregressive experiments compare SLM, a GRU and
a standard Transformer on the same held-out sequences.

## Environment

Run commands from the repository root in a Python 3.10 environment.
Install PyTorch for the target CPU or GPU, then install the remaining packages.

```bash
python -m pip install -r requirements.txt
```

Node2Vec requires a compatible PyG random-walk backend. Install the
[PyG extension wheels](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)
for the installed PyTorch and CUDA versions. With PyTorch 2.4 and PyG 2.6,
use torch-cluster or pyg-lib. Only load checkpoints from trusted sources.

The launchers accept Bash environment variables. Run them directly with Bash,
or submit them with Slurm from the repository root with the required compute
resources and environment. Larger complexes can require substantial CPU memory
during clique enumeration.

## Prepare data

```bash
export DATASET=texas
bash scripts/prepare.sh "$DATASET"
```

| Source | Dataset identifiers |
| --- | --- |
| WebKB | `texas`, `cornell`, `wisconsin` |
| WikipediaNetwork | `chameleon` |
| Coauthor | `coauthor_cs`, `coauthor_physics` |
| Amazon | `amazon_photo`, `amazon_computers` |
| HyperGCN coauthorship | `cora_ca` |
| ScHoLP | `scholp_contact_hs` |

The builders download and cache the input files. Graphs are expanded into
cliques through dimension three to support the upper-incidence diagnostic.
Cora-CA and Contact-HS use the downward closure of observed facets.
The split builder uses seed 42 and partitions target simplices into 85% training,
5% validation and 10% test. For each level it removes held-out simplices and
their cofaces from the training complex under `out/$DATASET/split/`.

## Representation learning

```bash
bash scripts/train_sgns.sbatch
TASK=lp bash scripts/evaluate.sbatch
TASK=nc bash scripts/evaluate.sbatch
```

The SGNS launcher specifies walk length, batch size, steps per epoch and loss
weights for each dataset. The eight graph datasets use multilevel supervision.
Cora-CA and Contact-HS use level-zero supervision. The default training seed
is 42. Evaluation uses seeds 42 through 51 with a shared checkpoint.

- Link prediction uses normalized dot products and reports AUC and average precision.
- Node classification uses a linear probe on seeded 60/20/20 node splits.
  Use macro-F1 for comparison. Skip this task for Contact-HS, which lacks labels.
- The contextual SLM embedding is identified by `slm_sgns_walk_k0`.
  Output tables are written under `out/results/` and `out/$DATASET/nc/`.

## Autoregressive prediction

```bash
for LEVEL in 1 2; do
  for MODEL in slm gru transformer; do
    LEVEL="$LEVEL" MODEL="$MODEL" bash scripts/train_ar.sbatch
  done
done
```

Each job trains one model and evaluates its best validation checkpoint.
For each query the evaluator ranks the target against 50 negatives with
a 75% frequent-candidate mixture. Context length is 32. MRR and AUC are
recorded per evaluation seed in `out/ar/<dataset>/k<level>/<model>/test_metrics.json`.
Use `--smoke` for a small training and evaluation run with shorter contexts.
The trainer requires a fresh output directory for each run.

## Upper-incidence diagnostic

```bash
TASK=upper LEVEL=1 bash scripts/evaluate.sbatch
TASK=upper LEVEL=2 bash scripts/evaluate.sbatch
```

This compares transition models with and without the upper boundary operator.
The output records the difference in held-out negative log likelihood.

## Component ablations

```bash
for variant in boundary_operators orientation_embeddings hodge_vs_ordinary; do
  ABLATION="$variant" bash ablations/train.sbatch
  ABLATION="$variant" TASK=lp bash scripts/evaluate.sbatch
  if [[ "$DATASET" != scholp_contact_hs ]]; then
    ABLATION="$variant" TASK=nc bash scripts/evaluate.sbatch
  fi
done
```

The variants disable boundary embeddings, disable orientation embeddings or
use ordinary graph walks. Each uses level-zero SGNS supervision and writes
to a separate checkpoint directory.

## Acknowledgments

OpenAI Codex and Anthropic Claude assisted with code development, writing, and editing.

## License

Apache License 2.0. See [LICENSE](LICENSE).
