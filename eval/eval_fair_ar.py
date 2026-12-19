"""Evaluate selected AR checkpoints on test sequences, with shared paper candidates."""
from __future__ import annotations
import argparse
import json
import hashlib
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from eval.eval_link_prediction import load_slm_model, _make_batcher
from eval.eval_ar_baselines import collect_level_sequences, _seq_is_val, score_ar, rank_metrics


def frequency_pool(batcher, level, offset, size, n_batches=200):
    counts = np.zeros(size, dtype=np.int64)
    for _ in range(n_batches):
        b = batcher.next_batch()
        ids = b.input_ids.cpu()
        held = _seq_is_val(ids, 10, 0) | _seq_is_val(ids, 10, 1)
        valid = (b.levels.cpu().numpy() == level) & ~held[:, None]
        values = ids.numpy()[valid] - offset
        counts += np.bincount(values, minlength=size)
    # Stable tie breaking by ID, no validation/test frequency information.
    return np.lexsort((np.arange(size), -counts))[:min(256, size)]


def sample_negatives(targets, pool, size, seed, n_neg=50):
    if size < 2:
        raise ValueError('At least two target simplices are required')
    rng = np.random.default_rng(seed)
    result = np.empty((len(targets), n_neg), dtype=np.int64)
    n_hard = round(.75 * n_neg)
    for i, target in enumerate(targets):
        allowed = pool[pool != target]
        # Replacement supports small vocabularies; always exclude the true target.
        hard = rng.choice(allowed, n_hard, replace=True) if len(allowed) else np.empty(0, dtype=np.int64)
        uniform = rng.integers(0, size - 1, n_neg - len(hard))
        uniform += uniform >= target
        result[i] = np.concatenate((hard, uniform))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--level', required=True, type=int, choices=[0, 1, 2])
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--seeds', default='42,43,44,45,46,47,48,49,50,51')
    p.add_argument('--max_pairs', type=int, default=50000)
    p.add_argument('--n_batches', type=int, default=2000)
    p.add_argument('--contexts', default='32')
    a = p.parse_args()
    state = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    data_dir = state['args']['data_dir']
    if state['args'].get('test_split_idx') != 1:
        raise ValueError('Checkpoint must have excluded test bucket 1 from training')
    del state
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, args, nk, offs, mask = load_slm_model(a.ckpt, data_dir, device)
    training_walk_type = args.walk_type
    # Keep the prediction task and candidate pool identical across ablations.
    # The ordinary-walk variant changes the training corpus, not the test law.
    args.walk_type = 'hodge_signed'
    # The corpus seed and every walk option are independent of model architecture.
    args.seed = 1701
    batcher = _make_batcher(args, data_dir, nk, offs, mask, device)
    pool = frequency_pool(batcher, a.level, offs[a.level], nk[a.level])
    rows = []
    for context in map(int, a.contexts.split(',')):
        if context > int(args.seq_len):
            raise ValueError('Context exceeds the trained position embedding range')
        # Context 32 needs a 33-token walk; only its first 32 tokens enter the model.
        # The split hash always uses the first 16 tokens, as in training.
        batcher.seq_len = max(int(args.seq_len), context + 1)
        for seed in map(int, a.seeds.split(',')):
            batcher.rng = np.random.default_rng(seed + 200003)
            inputs = collect_level_sequences(batcher, a.level, context, offs[a.level], nk[a.level],
                         a.n_batches, a.max_pairs, split_mode='val', val_split_mod=10, val_split_idx=1)
            if inputs[0] is None:
                raise ValueError(f'Too few held-out pairs for k={a.level}, context={context}')
            ctx, lv, ori, target = inputs
            neg = sample_negatives(target - offs[a.level], pool, nk[a.level], seed)
            pos_scores, neg_scores = score_ar(model, ctx, lv, ori, target, offs[a.level], nk[a.level],
                                             device, batch_size=64, neg_local=neg)
            metrics = rank_metrics(pos_scores, neg_scores)
            digest = hashlib.sha256()
            for values in (ctx, lv, ori, target, neg):
                digest.update(values.tobytes())
            row = dict(seed=seed, context=context, pairs=len(target),
                       test_examples_sha256=digest.hexdigest(), **metrics)
            rows.append(row)
            print(json.dumps(row), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(checkpoint=a.ckpt, level=a.level, test_bucket=1,
        protocol='50 negatives, 75% from top-256 training-frequency pool; true target excluded',
        training_seed=42, training_walk_type=training_walk_type,
        test_walk_type='hodge_signed', rows=rows), indent=2) + '\n')


if __name__ == '__main__':
    main()
