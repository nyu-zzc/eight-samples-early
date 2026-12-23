"""Supplementary leave-one-subject-out sensitivity check. No model selection."""
import argparse
import json
import time
from pathlib import Path

from run import (SEEDS, SHIFTS, EPOCHS, features, measure, train, csv_write, torch, np)

MODELS = ("magnitude", "complex", "complex_aug")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results/loso"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    tick = time.perf_counter()
    subjects = list(range(1,11))
    # Signal preprocessing operates on each trial and window individually.
    bank, labels = features(args.data, subjects, args.device, False, True)
    rows, summary = [], []
    for sid in subjects:
        selected = torch.arange(len(labels), device=args.device) // 720 == sid - 1
        assert selected.sum().item() == 720
        x = torch.index_select(bank, 1, torch.where(~selected)[0])
        y = labels[~selected]
        xt = torch.index_select(bank[:len(SHIFTS)], 1, torch.where(selected)[0])
        yt = labels[selected]
        for seed in SEEDS:
            for arm in MODELS:
                model, _ = train(x, y, seed, arm)
                scores, _ = measure(model, xt, yt, [sid], arm, seed)
                rows.extend(scores)
        del x, y, xt, yt, model
        for ep, shiftset in (("aligned", [0]), ("shifted", SHIFTS[1:]), ("extreme", [-16,16])):
            means = {m: np.mean([r["accuracy"] for r in rows if r["subject"]==sid
                      and r["offset"] in shiftset and r["arm"]==m]) for m in MODELS}
            summary.append(dict(subject=sid,endpoint=ep, **means,
                                gain_pp=100*(means["complex_aug"]-means["complex"])))
        csv_write(args.out / "scores.csv", rows)
        csv_write(args.out / "subjects.csv", summary)
        print(sid, round(time.perf_counter()-tick,1), "s", summary[-2], flush=True)
    meta = dict(seeds=SEEDS, epochs=EPOCHS, models=MODELS, offsets=SHIFTS,
                duration_s=round(time.perf_counter()-tick,2), torch=torch.__version__,
                design="Leave each person out of training once. Same locked protocol. Supplemental.")
    (args.out / "metadata.json").write_text(json.dumps(meta,indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
