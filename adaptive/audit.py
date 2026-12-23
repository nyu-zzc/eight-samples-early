"""Read-only, NumPy-only audit of paired temporal jitter experiments."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OFFSETS = (0, -2, 2, -4, 4, -8, 8, -16, 16)
IDS = {"dev": (5, 6), "test": (7, 8, 9, 10), "loso": tuple(range(1, 11))}
SEEDS = {"dev": (11, 22, 33), "test": tuple(range(11, 111, 11)), "loso": (11, 22, 33)}
FIXED = ("fixed4", "fixed8", "fixed16")
CANDIDATES = ("radius8", "target8", "radius16", "target16")
WINDOWS = 12 * 15 * 4


def check(ok, message):
    if not ok:
        raise ValueError(message)


def counts(path, stage, reference=False, *, batch=False):
    """Build a dense array of integer correct counts per arm, seed, person, shift."""
    seeds, people = SEEDS[stage], IDS[stage]
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        columns = set("arm seed subject offset ms n correct accuracy".split())
        if reference:
            columns.add("radius")
        check(rows.fieldnames and columns.issubset(rows.fieldnames), f"{path}: missing fields")
        check(len(set(rows.fieldnames)) == len(rows.fieldnames), f"{path}: duplicate fields")
        for line, row in enumerate(rows, 2):
            where = f"{path} line {line}"
            arm = row["arm"]
            if reference:
                arm = "fixed" + row["radius"]
                if arm not in FIXED:
                    continue
                check(row["arm"] == "complex_aug", f"{where}: unexpected sweep label")
            seed, person, d = map(int, (row["seed"], row["subject"], row["offset"]))
            check(arm and arm.strip() == arm, f"{where}: missing or malformed arm name")
            check(seed in seeds and person in people and d in OFFSETS, f"{where}: unexpected cell")
            check(float(row["ms"]) == d * 1000 / 256, f"{where}: sample-to-ms mismatch")
            hits = int(row["correct"])
            check(int(row["n"]) == WINDOWS and 0 <= hits <= WINDOWS, f"{where}: invalid counts")
            check(abs(float(row["accuracy"]) - hits/WINDOWS) < 1e-10, f"{where}: incorrect fraction")
            if arm not in values:
                values[arm] = np.full((len(seeds), len(people), len(OFFSETS)), -1, dtype=int)
            key = seeds.index(seed), people.index(person), OFFSETS.index(d)
            check(values[arm][key] == -1, f"{where}: duplicate cell")
            values[arm][key] = hits
    if batch:
        check(set(values) == {"batch_replay"}, f"{path}: expected only the within-batch control")
    else:
        check(set(FIXED) <= values.keys(), f"{path}: missing fixed arms {set(FIXED) - values.keys()}")
    if not reference and not batch:
        check(values.keys() - set(FIXED), f"{path}: no alternative to fixed training")
    for arm, x in values.items():
        check(np.all(x >= 0), f"{path}: missing {int((x < 0).sum())} cells in {arm}")
    return values


def selection(root, dev):
    """Derive both winners from counts only, with the stated tie breaks."""
    path = root/"selection.json"
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    check(set(dev) == set(FIXED+CANDIDATES), f"{path}: development arms mismatch")
    total = {a: int(dev[a][:, :, 1:].sum()) for a in CANDIDATES}
    for a, hits in total.items():
        fraction = hits / (dev[a][:, :, 1:].size * WINDOWS)
        check(abs(record["development_shifted"][a] - fraction) < 1e-12, f"{path}: score for {a}")
    winners = [max(pair, key=total.get) for pair in (CANDIDATES[:2], CANDIDATES[2:])]
    primary = max(winners, key=total.get)
    check(record["winners"] == winners and record["primary"] == primary, f"{path}: bad winners")
    print(f"Development selection verified: {winners}, primary {primary}.")
    return tuple(winners), primary


def metadata(path, stage, values, winners, primary):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    splits = {"dev": [[[1, 2, 3, 4], [5, 6]]],
              "test": [[[1, 2, 3, 4, 5, 6], [7, 8, 9, 10]]],
              "loso": [[[p for p in IDS["loso"] if p != s], [s]] for s in IDS["loso"]]}
    arms = FIXED + (CANDIDATES if stage == "dev" else winners + ("shuffled",))
    expected = {"stage": stage, "offsets": list(OFFSETS), "seeds": list(SEEDS[stage]),
                "epochs": 20, "warmup": 3, "splits": splits[stage], "arms": list(arms),
                "primary": None if stage == "dev" else primary}
    for key, value in expected.items():
        check(data[key] == value, f"{path}: unexpected {key}")
    check(set(arms) == values.keys(), f"{path}: arms differ from CSV")
    check(data["fixed_loso_source"] in ("refit", "prior sweep"), f"{path}: bad LOSO source")
    reused = data["fixed_loso_source"] == "prior sweep"
    check(stage == "loso" or not reused, f"{path}: unexpected reuse")
    return arms[len(FIXED):] if reused else arms


def training_records(folder, stage, arms, primary):
    """Check every recorded fit, epoch, and signed crop histogram."""
    folds = IDS["loso"] if stage == "loso" else (0,)
    n = {"dev": 4, "test": 6, "loso": 9}[stage] * WINDOWS
    keys = set(product(folds, SEEDS[stage], arms))
    def key(r):
        return int(r["fold"]), int(r["seed"]), r["arm"]
    times = set()
    with (folder/"time.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            elapsed = float(row["fit_seconds"])
            check(key(row) not in times and 0 < elapsed < np.inf, f"Bad timing {key(row)}")
            times.add(key(row))
    check(times == keys, f"{folder}: missing or extra fit records")
    hist, loss = {}, {}
    d = np.arange(-16, 17)
    probe = ("hardest_zero", "hardest_inner", "hardest_outer", "exploration", "worst_minus_aligned_nll")
    with (folder/"policy.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            arm, epoch = row["arm"], int(row["epoch"])
            k = key(row) + (epoch,)
            check(key(row) in keys and k not in hist and 1 <= epoch <= 20 and int(row["n_train"]) == n,
                  f"Bad epoch record {k}")
            name = primary if arm == "shuffled" else arm
            cap = 16 if name.endswith("16") else int(name[-1])
            loss[k] = float(row["train_nll"])
            h = hist[k] = np.array([int(row[f"d_{s}"]) for s in d])
            check(0 <= loss[k] < np.inf and h.sum() == n and h.min() >= 0 and not h[abs(d)>cap].any(),
                  f"Bad loss, sample count or offset cap {k}")
            for field, value in (("mean_abs_samples", h @ abs(d)), ("zero_fraction", h[16]),
                                 ("outer_fraction", h[abs(d)>cap//2].sum())):
                check(abs(float(row[field])-value/n) < 1e-10, f"{field} mismatch at {k}")
            if arm in CANDIDATES and epoch > 3:
                z, inner, outer, explore, excess = (float(row[s]) for s in probe)
                check(all(0 <= p <= 1 and abs(n*p-round(n*p)) < .001 for p in (z, inner, outer, explore))
                      and abs(z+inner+outer-1) < 1e-6 and 0 <= excess < np.inf, f"Invalid probe stats {k}")
            else:
                check(all(row[s] == "" for s in probe), f"Unexpected probe stats {k}")
    check(len(hist) == 20 * len(keys), f"{folder}: incomplete history")
    for fold, seed, arm in keys:
        control = "fixed16" if arm.endswith("16") else "fixed8"
        if arm in CANDIDATES and control in arms:
            for e in (1, 2, 3):
                k, ref = (fold, seed, arm, e), (fold, seed, control, e)
                check(np.array_equal(hist[k], hist[ref]) and loss[k] == loss[ref],
                      f"Warmup differs from matched control {k}")
    print(f"  Checked {len(keys)} training times and {len(hist)} epoch records.")
    if stage == "dev":
        return
    pairs = list(product(folds, SEEDS[stage]))
    names = {f"{f}_{a}_{s}" for f,s in pairs for a in (primary, "shuffled")}
    changed = 0
    with np.load(folder/"draws.npz", allow_pickle=False) as archive:
        check(set(archive.files) == names and len(archive.files) == len(names), "Unexpected draw keys")
        for fold, seed in pairs:
            a, b = [archive[f"{fold}_{arm}_{seed}"] for arm in (primary, "shuffled")]
            for arm, draws in ((primary, a), ("shuffled", b)):
                check(draws.shape == (20, n) and draws.dtype.kind == "i"
                      and draws.min() >= -16 and draws.max() <= 16, f"Bad offsets {fold, seed, arm}")
                for e, row in enumerate(draws, 1):
                    k = fold, seed, arm, e
                    actual = np.bincount(row + 16, minlength=33)
                    check(np.array_equal(actual, hist[k]), f"Offset log mismatch {k}")
                    check(np.array_equal(actual, hist[fold, seed, primary, e]), f"Unmatched histogram {k}")
            check(np.all((a != b).any(axis=1)), f"Unchanged replay epoch {fold, seed}")
            changed += np.count_nonzero(a != b)
    print(f"  Matched {20*len(pairs)} primary/replay histogram pairs, "
          f"{changed/(20*n*len(pairs)):.2%} of assigned offsets differ.")
    return hist, loss


def predictions(path, stage, values, reference=None):
    """Recreate each CSV cell from the labels and verify the original fixed8 run."""
    people, seeds = IDS[stage], SEEDS[stage]
    truth = np.tile(np.repeat(np.arange(12), 15*4), len(people))
    def key(arm, seed):
        return str(seed) if arm == "batch_replay" else f"{arm}_{seed}"
    expected = {"truth"} | {key(arm, seed) for arm in values for seed in seeds}
    with np.load(path, allow_pickle=False) as z:
        check(len(z.files) == len(expected) and set(z.files) == expected, f"{path}: unexpected keys")
        check(z["truth"].dtype.kind in "iu" and np.array_equal(z["truth"], truth),
              f"{path}: inconsistent label order")
        for arm, cube in values.items():
            for i, seed in enumerate(seeds):
                name = key(arm, seed)
                pred = z[name]
                check(pred.shape == (len(OFFSETS), len(truth)) and pred.dtype.kind in "iu"
                      and pred.min() >= 0 and pred.max() < 12, f"{path}: invalid labels in {name}")
                hits = (pred == truth).reshape(len(OFFSETS), len(people), WINDOWS).sum(axis=2).T
                check(np.array_equal(hits, cube[i]), f"{path}: predictions disagree with counts in {name}")
        print(f"  Verified {(len(expected)-1)*len(OFFSETS)*len(truth):,} predictions.")
        if reference is None:
            return
        if not reference.exists():
            print(f"  Reference absent. Skipping fixed8 archive comparison ({reference}).")
            return
        with np.load(reference, allow_pickle=False) as ref:
            check(np.array_equal(ref["truth"], truth), f"{reference}: labels differ")
            n = 0
            for seed in SEEDS["dev"]:
                baseline = ref[f"complex_aug_{seed}"]
                check(np.array_equal(z[f"fixed8_{seed}"], baseline),
                      f"{path}: fixed8 disagrees with original seed {seed}")
                n += baseline.size
            print(f"  All {n:,} fixed8 predictions match original seeds 11, 22, 33.")


def batch_replay(root, primary, hist, loss):
    """Check the saved control on CPU without reconstructing a device's batch order."""
    folder = root/"batch"
    values = counts(folder/"scores.csv", "test", batch=True)
    print("Within-batch shuffle control")
    predictions(folder/"predictions.npz", "test", values)

    # Each seed preserves the first three epochs exactly. Later training epochs
    # reassign crops to windows but preserve their signed offset counts.
    seeds = SEEDS["test"]
    n = 6 * WINDOWS
    with np.load(root/"test"/"draws.npz", allow_pickle=False) as source, \
         np.load(folder/"draws.npz", allow_pickle=False) as replay:
        check(sorted(replay.files) == sorted(map(str, seeds)), "Unexpected batch replay keys")
        for seed in seeds:
            a, b = source[f"0_{primary}_{seed}"], replay[str(seed)]
            check(b.shape == (20, n) and b.dtype.kind == "i" and b.min() >= -16 and b.max() <= 16,
                  f"Bad batch draws for seed {seed}")
            check(np.array_equal(a[:3], b[:3]), f"Warm-up changed for seed {seed}")
            check(np.all((a[3:] != b[3:]).any(axis=1)), f"Unchanged replay epoch for seed {seed}")
            for epoch, row in enumerate(b, 1):
                k = (0, seed, primary, epoch)
                check(np.array_equal(np.bincount(row + 16, minlength=33), hist[k]),
                      f"Batch replay histogram changed at {k}")
    seen = set()
    with (folder/"policy.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            seed, epoch = int(row["seed"]), int(row["epoch"])
            k = (0, seed, primary, epoch)
            check(k in hist and k not in seen and int(row["n_train"]) == n, f"Bad batch epoch {k}")
            seen.add(k)
            logged = [int(row[f"d_{s}"]) for s in range(-16, 17)]
            check(np.array_equal(logged, hist[k]), f"Bad batch policy counts at {k}")
            nll = float(row["train_nll"])
            check(0 <= nll < np.inf and (epoch > 3 or loss[k] == nll), f"Bad batch loss at {k}")
    check(len(seen) == 20 * len(seeds), "Incomplete batch policy history")
    print(f"  Matched {len(seen)} epoch histograms and {3*len(seeds)} warm-up losses.")
    return values


def report(values, stage, details, primary):
    """Take differences before averaging. Each axis carries uniform weights."""
    print("  Accuracies (%) and paired changes from fixed8 (pp)")
    for arm, hits in values.items():
        by_shift = hits.mean(axis=(0, 1)) * (100 / WINDOWS)
        # Keep integer differences until averaging so paired ties remain exact.
        delta = hits - values["fixed8"]
        per_offset = delta.mean(axis=(0, 1)) * (100 / WINDOWS)
        shifted = delta[:, :, 1:]
        people = shifted.mean(axis=(0, 2)) * (100 / WINDOWS)
        seed = shifted.mean(axis=(1, 2)) * (100 / WINDOWS)
        print(f"  {arm:<18} aligned {by_shift[0]:.4f} ({per_offset[0]:+.4f}), "
              f"shifted {by_shift[1:].mean():.4f} ({shifted.mean()*100/WINDOWS:+.4f}), "
              f"extreme {by_shift[-2:].mean():.4f} ({delta[:, :, -2:].mean()*100/WINDOWS:+.4f})")
        if arm not in FIXED:
            omission = (people.sum() - people) / (len(people) - 1)
            print(f"    Shifted gains positive for {int((people>0).sum())}/{len(people)} people, "
                  f"{int((seed>0).sum())}/{len(seed)} seeds. Omit one person: "
                  f"{omission.min():+.4f} to {omission.max():+.4f} pp.")
            if details:
                for label, keys, changes in [
                    ("subject", IDS[stage], people),
                    ("seed", SEEDS[stage], seed),
                    ("offset", OFFSETS, per_offset),
                ]:
                    print("    " + label + " " + "  ".join(f"{k}:{v:+.4f}" for k,v in zip(keys, changes)))
    if stage != "dev":
        matched = "fixed16" if primary.endswith("16") else "fixed8"
        print("  Primary shifted comparison with controls (pp)")
        for ref in dict.fromkeys(("fixed8", matched, "shuffled", "batch_replay")):
            if ref not in values:
                continue
            paired = (values[primary] - values[ref])[:, :, 1:]
            seed = paired.mean(axis=(1, 2)) * (100 / WINDOWS)
            person = paired.mean(axis=(0, 2)) * (100 / WINDOWS)
            print(f"    {primary} minus {ref}: {seed.mean():+.4f}. Improved for "
                  f"{int((person>0).sum())}/{len(person)} people and {int((seed>0).sum())}/{len(seed)} seeds.")
            inner, edge = paired[:, :, :6], paired[:, :, 6:]
            print(f"      Six shifts up to 8 samples: {inner.mean()*100/WINDOWS:+.4f} pp. "
                  f"Two extremes: {edge.mean()*100/WINDOWS:+.4f} pp. "
                  f"Net correct decisions: {inner.sum():+d} and {edge.sum():+d}, respectively.")
        if stage == "test":
            old = (values[primary] - values["fixed8"])[:3, :, 1:]
            print(f"    {primary} minus fixed8, original three seeds: {old.mean()*100/WINDOWS:+.4f} pp.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=HERE/"results",
                   help="Folder containing stages. All checks require dev/scores.csv and selection.json.")
    reference_root=HERE.parent/"results" if (HERE.parent/"results"/"sweep").is_dir() else HERE.parent/"SSVEP_Timing"/"results"
    p.add_argument("--reference", type=Path, default=reference_root,
                   help="Original results root. Missing reference files skip only cross-study checks.")
    p.add_argument("--stages", nargs="+", choices=tuple(IDS), default=list(IDS))
    p.add_argument("--batch", action="store_true",
                   help="Include test predictions and training records for the within-batch shuffle")
    p.add_argument("--details", action="store_true", help="Show individual paired changes by seed, person and offset")
    args = p.parse_args()
    if args.batch and "test" not in args.stages:
        p.error("--batch requires the test stage")
    dev = counts(args.results/"dev"/"scores.csv", "dev")
    winners, primary = selection(args.results, dev)
    for stage in args.stages:
        folder = args.results/stage
        values = dev if stage == "dev" else counts(folder/"scores.csv", stage)
        trained = metadata(folder/"metadata.json", stage, values, winners, primary)
        print(f"{stage}: {sum(x.size for x in values.values()):,} verified cells.")
        records = training_records(folder, stage, trained, primary)
        if stage != "loso":
            predictions(folder/"predictions.npz", stage, values, args.reference/stage/"predictions.npz")
            if stage == "test" and args.batch:
                values.update(batch_replay(args.results, primary, *records))
        else:
            reference = args.reference/"sweep"/"scores.csv"
            if reference.exists():
                old = counts(reference, stage, reference=True)
                for arm in FIXED:
                    check(np.array_equal(old[arm], values[arm]), f"{arm}: differs from original sweep")
                print(f"  All {sum(x.size for x in old.values()):,} fixed LOSO counts match the original sweep.")
            else:
                print(f"  Reference absent. Skipping fixed LOSO comparison ({reference}).")
        report(values, stage, args.details, primary)
    print("Checks passed. Seeds and offsets reuse people. Omission means no model was refit.")


if __name__ == "__main__":
    main()
