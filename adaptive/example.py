"""Recover a small permutation cycle from the first adaptive training epoch."""
from pathlib import Path
import argparse
import numpy as np

def example(root, data, device):
    from adaptive import torch, fit, features, OFFSETS, WARMUP, csv_write
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    bank, y = features(data, range(1, 7), device, False, True, bank_offsets=OFFSETS)
    seed = 11
    log = {}
    _, draws, _, _ = fit(bank, y, seed, 'radius16', example_log=log)
    with np.load(root/'test'/'draws.npz') as src, np.load(root/'batch'/'draws.npz') as dst:
        original = src[f'0_radius16_{seed}']
        shuffled = dst[str(seed)][WARMUP]
        np.testing.assert_array_equal(draws.cpu().numpy(), original)
        np.testing.assert_array_equal(log['chosen'], original[WARMUP])
    # Recreate batch order through the first adaptive epoch and its shuffle.
    order = torch.Generator(device=device).manual_seed(seed+505)
    permute = torch.Generator(device=device).manual_seed(seed+2505)
    for _ in range(WARMUP+1):
        batches = torch.randperm(len(y), device=device, generator=order).split(128)
        for batch in batches:
            torch.randint(33, batch.shape, device=device, generator=order)
    for k, batch in enumerate(batches, 1):
        perm = torch.randperm(len(batch), device=device, generator=permute).cpu().numpy()
        ids = batch.cpu().numpy()
        np.testing.assert_array_equal(log['chosen'][ids[perm]], shuffled[ids])
        seen = set()
        for start in range(len(ids)):
            if start in seen:
                continue
            cycle = []
            j = start
            while j not in seen:
                seen.add(j)
                cycle.append(ids[j])
                j = perm[j]
            if len(cycle) != 4 or any(log['explore'][cycle]):
                continue
            if len(set(log['chosen'][cycle])) < 4:
                continue
            rows = []
            for i in cycle:
                worst = int(log['hardest'][i])
                radius = 0 if worst == 0 else 8 if abs(worst) <= 8 else 16
                rows.append(dict(seed=seed, epoch=WARMUP+1, batch=k, window=i,
                                 inner=log['probes'][i,2], outer=log['probes'][i,4],
                                 hardest=worst, radius=radius, chosen=log['chosen'][i],
                                 shuffled=shuffled[i]))
            print(rows)
            csv_write(root/'example.csv', rows)
            return
    raise ValueError("No suitable four-window cycle in this run")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=Path('results'))
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    example(args.results, args.data, args.device)
