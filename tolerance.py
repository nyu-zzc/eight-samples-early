"""Expected accuracy under assumed timing spreads using real held-out EEG crops."""
import argparse
import csv
from pathlib import Path

import run
import numpy as np
import torch
from scipy.special import ndtr

SUBJECTS = (7, 8, 9, 10)
ARMS = ("complex", "complex_aug")
OFFSETS = tuple(range(-16, 17))
SIGMAS_MS = (0, 2, 4, 8, 12, 16, 24, 32, 48)
MS = 1000 / run.FS


def probabilities(sigma_ms):
    """Distribution of clip(round(normal(0, sigma_ms) / MS), -16, 16)."""
    if sigma_ms < 0 or not np.isfinite(sigma_ms):
        raise ValueError("Standard deviation must be finite and nonnegative")
    if sigma_ms == 0:
        return (np.asarray(OFFSETS) == 0).astype(float)
    # Integrate the lower half only and reflect it to avoid subtracting CDFs near 1.
    breakpoints = (np.arange(-16, 0) + 0.5) * MS / sigma_ms
    left = np.diff(ndtr(breakpoints), prepend=0.0)
    p = np.r_[left, 1 - 2 * left.sum(), left[::-1]]
    if (p < 0).any() or not np.isclose(p.sum(), 1.0):
        raise ArithmeticError("Invalid probability mass")
    return p


@torch.inference_mode()
def evaluate(data, results, device):
    bank, truth = run.features(data, SUBJECTS, device, False, False, bank_offsets=OFFSETS)
    truth = truth.cpu().numpy()
    rows, checks = [], []
    model = run.network().to(device).eval()
    with np.load(results / "test" / "predictions.npz") as ref:
        np.testing.assert_array_equal(ref["truth"], truth)
        for arm in ARMS:
            for seed in run.SEEDS:
                key = f"{arm}_{seed}"
                path = results / "phase" / "checkpoints" / (key + ".pt")
                model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                original = ref[key]
                for d, z in zip(OFFSETS, bank, strict=True):
                    logits = torch.cat([model(run.channels(b, arm)) for b in z.split(512)])
                    pred = logits.argmax(1).cpu().numpy()
                    if d in run.SHIFTS:
                        archived = original[run.SHIFTS.index(d)]
                        checks.append(dict(arm=arm, seed=seed, offset=d, n=len(pred),
                                           matches=int((pred == archived).sum())))
                        np.testing.assert_array_equal(pred, archived)
                    hits = (pred == truth).reshape(len(SUBJECTS), 720)
                    for sid, h in zip(SUBJECTS, hits, strict=True):
                        rows.append(dict(seed=seed, subject=sid, arm=arm, offset=d, ms=d * MS,
                                         n=len(h), correct=int(h.sum()), accuracy=float(h.mean())))
    return rows, checks


def integrate(rows):
    """Average over the timing distribution, then seeds and finally people."""
    grid = {(r["arm"], r["seed"], r["subject"], r["offset"]): r["accuracy"] for r in rows}
    if len(grid) != len(rows) or len(grid) != len(ARMS)*len(run.SEEDS)*len(SUBJECTS)*len(OFFSETS):
        raise ValueError("Missing or duplicate scores")
    scores = np.array([[[[grid[a, k, s, d] for d in OFFSETS] for s in SUBJECTS]
                        for k in run.SEEDS] for a in ARMS])
    summary, weights, individual = [], [], []
    for sigma in SIGMAS_MS:
        p = probabilities(sigma)
        weights.extend(dict(sigma_ms=sigma, offset=d, ms=d * MS, probability=w)
                       for d, w in zip(OFFSETS, p, strict=True))
        expected = scores @ p
        for i, seed in enumerate(run.SEEDS):
            for j, sid in enumerate(SUBJECTS):
                base, aug = expected[:, i, j]
                individual.append(dict(sigma_ms=sigma, seed=seed, subject=sid,
                                       complex=base, complex_aug=aug, delta_pp=100*(aug-base)))
        base, aug = expected.mean(axis=1)
        row = dict(sigma_ms=sigma, complex=base.mean(), complex_aug=aug.mean(),
                   delta_pp=100*(aug-base).mean(), p_zero=p[16], p_edge=p[0]+p[-1],
                   realized_sd_ms=np.sqrt(p @ (np.asarray(OFFSETS)*MS)**2))
        for j, sid in enumerate(SUBJECTS):
            row[f"subject_{sid}_complex"] = base[j]
            row[f"subject_{sid}_complex_aug"] = aug[j]
            row[f"subject_{sid}_delta_pp"] = 100*(aug[j]-base[j])
        summary.append(row)
    return summary, weights, individual


def verify(results):
    """Validate the saved score grid and all derived tables, without inference or writes."""
    out = results / "tolerance"

    def read(path):
        with path.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    raw = read(out / "scores.csv")
    cells = {(r["arm"], r["seed"], r["subject"], r["offset"]): r for r in raw}
    original = [r for r in read(results / "test" / "scores.csv") if r["arm"] in ARMS]
    if len(original) != len(ARMS)*len(run.SEEDS)*len(SUBJECTS)*len(run.SHIFTS):
        raise ValueError("Incomplete reference grid")
    for r in original:
        if cells[r["arm"], r["seed"], r["subject"], r["offset"]] != r:
            raise ValueError("Disagreement with main test scores")
    agreements = read(out / "agreement.csv")
    keys = {(r["arm"], int(r["seed"]), int(r["offset"])) for r in agreements}
    wanted = {(arm, k, d) for arm in ARMS for k in run.SEEDS for d in run.SHIFTS}
    if keys != wanted or len(keys) != len(agreements) or any(
            int(r["matches"]) != int(r["n"]) or int(r["n"]) != 2880 for r in agreements):
        raise ValueError("Failed or incomplete prediction agreement checks")
    rows = []
    for r in raw:
        count, n, d = int(r["correct"]), int(r["n"]), int(r["offset"])
        if (n != 720 or not 0 <= count <= n or float(r["ms"]) != d*MS or
                float(r["accuracy"]) != count/n):
            raise ValueError(f"Inconsistent counts or timing in {r}")
        rows.append(dict(arm=r["arm"], seed=int(r["seed"]), subject=int(r["subject"]),
                         offset=d, accuracy=count/n))
    for name, expected in zip(("summary", "weights", "expected"), integrate(rows), strict=True):
        saved = read(out / f"{name}.csv")
        for got, want in zip(saved, expected, strict=True):
            np.testing.assert_allclose([float(got[k]) for k in want], list(want.values()),
                                       rtol=1e-12, atol=1e-12, err_msg=f"{name}.csv mismatch")
    print("Verified timing tables and archived agreement counts.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--verify-only", action="store_true", help="Read and check saved CSVs only.")
    args = parser.parse_args()
    if args.verify_only:
        verify(args.results)
        return
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    rows, checks = evaluate(args.data, args.results, args.device)
    summary, weights, individual = integrate(rows)
    out = args.results / "tolerance"
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [("scores", rows), ("agreement", checks), ("weights", weights),
                       ("expected", individual), ("summary", summary)]:
        run.csv_write(out / f"{name}.csv", data)
    print("Archived predictions verified:", sum(c["matches"] for c in checks))
    for r in summary:
        print(f"{r['sigma_ms']:2} ms   {r['complex']:.3%} -> {r['complex_aug']:.3%}"
              f"   gain {r['delta_pp']:+.3f} pp   S09 {r['subject_9_delta_pp']:+.3f} pp")


if __name__ == "__main__":
    main()
