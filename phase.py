"""Exploratory phase intervention on a fixed nominal spectral representation."""
import argparse
import csv
from pathlib import Path

import run
import numpy as np
import torch

ARMS = ("complex", "complex_aug")
SUBJECTS = (7, 8, 9, 10)
SCRAMBLE_SEED = 20261221


def ramp(device):
    """A later crop advances a stationary component's phase at its own frequency."""
    k = torch.arange(10, 120, device=device, dtype=torch.float64)
    offsets = torch.tensor(run.SHIFTS, device=device)
    phi = (2 * torch.pi / 874) * offsets[:, None] * k
    return torch.polar(torch.ones_like(phi), phi).to(torch.complex64)[:, None, None, :]


def scramble(z):
    """Use one fixed phase draw per window, bin and channel. Reuse channel 0 for shared noise."""
    rng = torch.Generator(device=z.device).manual_seed(SCRAMBLE_SEED)
    phi = 2 * torch.pi * torch.rand(z.shape, generator=rng, device=z.device)
    unit = torch.polar(torch.ones_like(phi), phi)
    return {"shared": z * unit[:, :1], "independent": z * unit}


@torch.inference_mode()
def random_scores(model, z, labels, arm, seed, kind):
    logits = torch.cat([model(run.channels(b, arm)) for b in z.split(512)])
    correct = (logits.argmax(1) == labels).reshape(len(SUBJECTS), -1)
    for sid, hits in zip(SUBJECTS, correct):
        count = int(hits.sum())
        yield dict(seed=seed, subject=sid, arm=arm, intervention=kind, n=len(hits),
                   correct=count, accuracy=count / len(hits))


def summarize(directory):
    """Pair by person, training seed and offset before averaging over the same grid."""
    cells = {}
    for filename in ("scores.csv", "scramble.csv"):
        with (directory / filename).open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                key = (row["intervention"], row["arm"], int(row["subject"]),
                       int(row["seed"]), int(row.get("offset", 0)))
                if key in cells or int(row["n"]) != 720:
                    raise ValueError(f"Duplicate or incomplete cell: {key}")
                cells[key] = int(row["correct"]) / 720
    rows = []
    for kind in ("crop", "ramp", "shared", "independent"):
        endpoints = ({"aligned": [0], "shifted": run.SHIFTS[1:], "extreme": [-16, 16]}
                     if kind in ("crop", "ramp") else {"scrambled": [0]})
        for endpoint, shifts in endpoints.items():
            a = np.array([[[cells[kind, arm, sid, seed, d] for seed in run.SEEDS for d in shifts]
                           for sid in SUBJECTS] for arm in ARMS])
            delta = 100 * (a[1] - a[0]).mean(axis=1)
            rows.append(dict(intervention=kind, endpoint=endpoint, complex=a[0].mean(),
                             complex_aug=a[1].mean(), delta_pp=delta.mean(),
                             **{f"subject_{sid}_delta_pp": v for sid, v in zip(SUBJECTS, delta)}))
    run.csv_write(directory / "summary.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--summary-only", action="store_true",
                   help="Rebuild summary.csv from saved per-subject CSVs without training.")
    args = p.parse_args()
    out = args.results / "phase"
    if args.summary_only:
        summarize(out)
        return
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    train, y = run.features(args.data, range(1, 7), args.device, False, True)
    real, truth = run.features(args.data, SUBJECTS, args.device, False, False)
    synthetic = real[0] * ramp(args.device)
    random_inputs = scramble(real[0])
    for x in [*synthetic, *random_inputs.values()]:
        torch.testing.assert_close(x.abs(), real[0].abs(), rtol=1e-6, atol=1e-6)
    scores, checks, ablations = [], [], []
    with np.load(args.results / "test" / "predictions.npz") as ref:
        np.testing.assert_array_equal(truth.cpu().numpy(), ref["truth"])
        for seed in run.SEEDS:
            for arm in ARMS:
                model, _ = run.train(train, y, seed, arm)
                state = {key: v.detach().cpu() for key, v in model.state_dict().items()}
                torch.save(state, checkpoints / f"{arm}_{seed}.pt")
                a, p_real = run.measure(model, real, truth, SUBJECTS, arm, seed)
                b, p_syn = run.measure(model, synthetic, truth, SUBJECTS, arm, seed)
                old = ref[f"{arm}_{seed}"]
                np.testing.assert_array_equal(p_syn[0], p_real[0])
                for i, step in enumerate(run.SHIFTS):
                    checks.append(dict(seed=seed, arm=arm, offset=step, n=len(truth),
                                       reference_matches=int((old[i] == p_real[i]).sum()),
                                       ramp_crop_matches=int((p_syn[i] == p_real[i]).sum())))
                for kind, rows in [("crop", a), ("ramp", b)]:
                    scores.extend(dict(intervention=kind, **r) for r in rows)
                for kind, z in random_inputs.items():
                    ablations.extend(random_scores(model, z, truth, arm, seed, kind))
                print(seed, arm, "matches", (old == p_real).mean(), flush=True)
    run.csv_write(out / "scores.csv", scores)
    run.csv_write(out / "agreement.csv", checks)
    run.csv_write(out / "scramble.csv", ablations)
    summarize(out)
    if args.device.startswith("cuda"):
        print("Peak allocated MiB:", torch.cuda.max_memory_allocated() / 2**20)


if __name__ == "__main__":
    main()
