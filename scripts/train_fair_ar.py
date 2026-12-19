"""Train and evaluate SLM, Transformer or GRU on simplex walks."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FIXED_LR = 3e-4
DATASETS = ['texas', 'cornell', 'wisconsin', 'chameleon', 'coauthor_cs',
            'coauthor_physics', 'amazon_photo', 'amazon_computers',
            'scholp_contact_hs', 'cora_ca']


def training_args(dataset, level, model, lr, output, smoke=False):
    small = dataset in ['texas', 'cornell', 'wisconsin', 'scholp_contact_hs']
    args = dict(data_dir=str(ROOT / 'out' / dataset / 'split' / f'train_complex_k{level}'),
        out_dir=str(output), objective='causal', sequence_model=model,
        causal_target_level=level, causal_level_decay=0, seed=42, kmax=2,
        hidden=256, dec_layers=6, dec_heads=8, mlp_ratio=4, dropout=.2,
        seq_len=32, batch_tokens=256 if small else 512, grad_accum=4,
        steps_per_epoch=500 if small else 2000, epochs=50, patience=15,
        lr=lr, weight_decay=.01, lr_schedule='cosine', min_lr=1e-5,
        warmup_steps=100, max_grad_norm=1, ema=0, min_delta_pct=0,
        early_stop_metric='nll', val_steps=200, val_every_epochs=1,
        val_split_mod=10, val_split_idx=0, test_split_idx=1,
        val_split_unit='sequence', train_exclude_val_split=1, fixed_val_walks=1,
        walk_levels=str(level), walk_type='hodge_signed', use_top_cofaces=1,
        restart_prob=.25, forbid_immediate_backtrack=1, k0_no_stay=1,
        batcher_workers=4, neighbor_cache_size=10000,
        use_orient=int(model == 'slm'), use_boundary_emb=int(model == 'slm'),
        sgns_separate_ctx=0, walk_tok_align_weight=0, tie_weights=1,
        embed_dtype='fp32', grad_ckpt=int(model != 'gru'), log_every=1000,
        runtime_checks=0)
    if smoke:
        args.update(hidden=32, dec_heads=4, seq_len=16, batch_tokens=160,
                    steps_per_epoch=4, epochs=1, val_steps=8, warmup_steps=1,
                    batcher_workers=0, grad_ckpt=0)
    return [item for key, val in args.items() for item in ('--' + key, str(val))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=DATASETS)
    parser.add_argument('--level', type=int, required=True, choices=[1, 2])
    parser.add_argument('--model', choices=['slm', 'transformer', 'gru'], default='slm')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--dry_run', action='store_true')
    a = parser.parse_args()
    output = ROOT / 'out' / ('smoke' if a.smoke else 'ar') / a.dataset / f'k{a.level}' / a.model
    args = training_args(a.dataset, a.level, a.model, FIXED_LR, output, a.smoke)
    if a.dry_run:
        print(json.dumps(args))
        return
    output.mkdir(parents=True, exist_ok=False)
    subprocess.run([sys.executable, '-m', 'src.slm_run', *args], cwd=ROOT, check=True)
    command = [sys.executable, 'eval/eval_fair_ar.py', '--ckpt', str(output / 'causal' / 'best.pt'),
               '--level', str(a.level), '--output', str(output / 'test_metrics.json')]
    if a.smoke:
        command += ['--seeds', '42', '--max_pairs', '128', '--n_batches', '100', '--contexts', '8']
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
