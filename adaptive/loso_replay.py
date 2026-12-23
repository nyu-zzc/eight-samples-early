"""Five within-minibatch shuffles for each leave-one-subject-out fit.

Training needs the original LOSO choices and hardware-compatible RNG streams.
The offline audit uses NumPy and the saved experiment records.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

REPEATS = range(1, 6)
N = 9 * 720
BATCH = 128


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def source(root):
    meta = json.loads((root / "loso" / "metadata.json").read_text())
    active = json.loads((root / "selection.json").read_text())["primary"]
    assert active == meta["primary"]
    losses = {(int(r["fold"]), int(r["seed"]), int(r["epoch"])): float(r["train_nll"])
              for r in records(root / "loso" / "policy.csv") if r["arm"] == active}
    return meta, active, losses


def shuffle_seed(seed, repeat):
    return seed + 2505 + (repeat - 1) * 10000


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def membership(seed, cap, device, epochs):
    """Reconstruct batch membership from fit(), including all RNG advances."""
    import torch
    gen = torch.Generator(device=device).manual_seed(seed + 505)
    ids = np.empty((epochs, N), dtype=np.uint8)
    for epoch in range(epochs):
        order = torch.randperm(N, device=device, generator=gen)
        for batch in order.split(BATCH):
            torch.randint(2 * cap + 1, batch.shape, device=device, generator=gen)
        ids[epoch, order.cpu().numpy()] = np.arange(N) // BATCH
    return ids


def histograms(draws, groups):
    """Counts by epoch, minibatch and signed offset, including the short last batch."""
    assert draws.shape == groups.shape and draws.min() >= -16 and draws.max() <= 16
    nb = (N + BATCH - 1) // BATCH
    bins = (np.arange(len(groups))[:, None] * nb + groups) * 33 + 16 + draws
    counts = np.bincount(bins.ravel(), minlength=len(draws) * nb * 33)
    return counts.reshape(len(draws), nb, 33).astype(np.uint8)


def run(root, data, device):
    from adaptive import (torch, fit, measure, features, arm_info, csv_write, partitions,
                          OFFSETS, SHIFTS, EPOCHS, WARMUP, SEEDS)

    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    meta, active, losses = source(root)
    assert (meta["epochs"], meta["warmup"]) == (EPOCHS, WARMUP)
    assert tuple(meta["seeds"]) == SEEDS and tuple(meta["offsets"]) == SHIFTS
    assert meta["splits"] == [list(pair) for pair in partitions("loso")]
    out = root / "loso_replay"
    if out.exists():
        raise FileExistsError(f"Use a fresh output folder. Found {out}")
    bank, y = features(data, range(1, 11), device, False, True, bank_offsets=OFFSETS)
    cap = arm_info(active)[1]
    groups = {s: membership(s, cap, device, EPOCHS) for s in SEEDS}
    out.mkdir()
    # One membership array per seed suffices for all 10 folds and 5 repeats.
    np.savez_compressed(out / "batches.npz", **{str(s): g for s, g in groups.items()})
    counts, audit, preds = [], [], {"truth": y[:720].cpu().numpy().astype(np.uint8)}
    with np.load(root / "loso" / "draws.npz") as src:
        for train, test in partitions("loso"):
            fold = test[0]
            ix = torch.cat([torch.arange((p - 1)*720, p*720, device=device) for p in train])
            vi = torch.arange((fold - 1)*720, fold*720, device=device)
            x, t = bank.index_select(1, ix), y[ix]
            z, u = bank[:len(SHIFTS)].index_select(1, vi), y[vi]
            for seed in SEEDS:
                original = src[f"{fold}_{active}_{seed}"]
                replay = torch.as_tensor(original, dtype=torch.long, device=device)
                reference = histograms(original, groups[seed])
                for repeat in REPEATS:
                    # Only this generator changes across repeats of the same fit.
                    perm = shuffle_seed(seed, repeat)
                    model, draws, hist, seconds = fit(x, t, seed, active, replay,
                                                     within_batch=True, perm_seed=perm)
                    d = draws.cpu().numpy().astype(np.int8)
                    observed = histograms(d, groups[seed])
                    np.testing.assert_array_equal(observed, reference)
                    np.testing.assert_array_equal(d[:WARMUP], original[:WARMUP])
                    warm = {f"nll_{e}": hist[e-1]["train_nll"] for e in range(1, WARMUP + 1)}
                    assert list(warm.values()) == [losses[fold, seed, e] for e in range(1, WARMUP+1)]
                    # Keep fingerprints, so that auditing needs no full replay traces.
                    audit.append(dict(subject=fold, seed=seed, repeat=repeat, perm_seed=perm,
                                      **warm, warmup_sha256=digest(d[:WARMUP]),
                                      batches_sha256=digest(observed), draws_sha256=digest(d)))
                    scores, pred = measure(model, z, u, test, "complex_aug", seed)
                    counts.extend(dict(row, arm="batch_replay", repeat=repeat) for row in scores)
                    preds[f"{fold}_{seed}_{repeat}"] = pred
                    print(f"S{fold:02d} seed {seed} replay {repeat} {seconds:.2f}s", flush=True)
                    del model, draws
            del x, z
            csv_write(out / "scores.csv", counts)
            csv_write(out / "checks.csv", audit)
    np.savez_compressed(out / "predictions.npz", **preds)
    details = dict(source_arm=active, repeats=list(REPEATS), seeds=SEEDS, epochs=EPOCHS,
                   warmup=WARMUP, batch_size=BATCH, offsets=SHIFTS,
                   torch=torch.__version__, device=torch.cuda.get_device_name() if device=="cuda" else "CPU")
    (out / "metadata.json").write_text(json.dumps(details, indent=2)+"\n", encoding="utf-8")


def verify(root):
    """Check score rows and training fingerprints with NumPy only, on any device."""
    meta, active, losses = source(root)
    out = root / "loso_replay"
    info = json.loads((out / "metadata.json").read_text())
    epochs, warmup = meta["epochs"], meta["warmup"]
    seeds, offsets = meta["seeds"], meta["offsets"]
    assert info["source_arm"] == active and info["batch_size"] == BATCH
    assert info["repeats"] == list(REPEATS) and len(meta["splits"]) == 10
    assert all(info[k] == meta[k] for k in ("epochs", "warmup", "seeds", "offsets"))

    logs = records(out / "checks.csv")
    rows = records(out / "scores.csv")

    def key(row):
        return int(row["subject"]), int(row["seed"]), int(row["repeat"])

    checks = {key(r): r for r in logs}
    scores = {(*key(r), int(r["offset"])): r for r in rows}
    assert len(checks) == len(logs) == 10 * len(seeds) * len(REPEATS)
    assert len(scores) == len(rows) == len(checks) * len(offsets)
    batch_counts = np.bincount(np.arange(N) // BATCH)
    with (np.load(out / "batches.npz") as batches,
          np.load(root / "loso" / "draws.npz") as src,
          np.load(out / "predictions.npz") as pred):
        truth = np.repeat(np.arange(12), 60)
        np.testing.assert_array_equal(pred["truth"], truth)
        assert len(pred.files) == 1 + len(checks)
        for seed in seeds:
            groups = batches[str(seed)]
            assert groups.shape == (epochs, N)
            for ids in groups:
                np.testing.assert_array_equal(np.bincount(ids), batch_counts)
            for fold in range(1, 11):
                original = src[f"{fold}_{active}_{seed}"]
                fingerprint = digest(histograms(original, groups))
                schedules = {digest(original)}
                for rep in REPEATS:
                    record = checks[fold, seed, rep]
                    assert int(record["perm_seed"]) == shuffle_seed(seed, rep)
                    assert record["warmup_sha256"] == digest(original[:warmup])
                    assert record["batches_sha256"] == fingerprint
                    assert record["draws_sha256"] not in schedules
                    schedules.add(record["draws_sha256"])
                    for e in range(1, warmup + 1):
                        assert float(record[f"nll_{e}"]) == losses[fold, seed, e]
                    labels = pred[f"{fold}_{seed}_{rep}"]
                    assert labels.shape == (len(offsets), 720)
                    assert labels.min() >= 0 and labels.max() < 12
                    for d, correct in zip(offsets, (labels == truth).sum(axis=1)):
                        row = scores[fold, seed, rep, d]
                        assert row["arm"] == "batch_replay" and int(row["n"]) == 720
                        assert float(row["ms"]) == 1000 * d / 256
                        assert int(row["correct"]) == correct
                        assert float(row["accuracy"]) == correct / 720

    matched = len(checks) * epochs * len(batch_counts)
    print(f"Checked {len(checks)} fits, {len(checks)*warmup} warm-up losses, "
          f"fingerprints for {matched:,} minibatches and {len(scores)} prediction counts.")
    adaptive = [r for r in records(root / "loso" / "scores.csv") if r["arm"] == active]
    assert len(adaptive) * len(REPEATS) == len(rows)

    def accuracy(data, selected):
        hits = [int(r["correct"]) for r in data if int(r["offset"]) in selected]
        return 100 * sum(hits) / (720 * len(hits))

    for label, selected in [("on time", {0}), ("shifted", set(offsets) - {0}),
                            ("inner", {-8, -4, -2, 2, 4, 8}), ("outer", {-16, 16})]:
        a, b = accuracy(adaptive, selected), accuracy(rows, selected)
        print(f"{label}: {active} {a:.5f}% vs mean replay {b:.5f}%, delta {a-b:+.5f} pp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"),
                        help="Adaptive results containing selection.json and loso/")
    parser.add_argument("--data", type=Path, default=Path("data"),
                        help="12JFPM MAT files for training")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--verify-only", action="store_true",
                        help="Check the saved replay without EEG files or PyTorch")
    args = parser.parse_args()
    if not args.verify_only:
        from adaptive import torch
        run(args.results, args.data, args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    verify(args.results)
