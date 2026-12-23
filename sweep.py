"""Exploratory training-radius sweep, with paired leave-one-participant-out folds."""
import argparse
import csv
import json
import time
from pathlib import Path

from run import SEEDS, SHIFTS, csv_write, features, train, measure, torch, np

RADII = (0, 2, 4, 8, 16)
OFFSETS = tuple(dict.fromkeys(SHIFTS + tuple(range(-16, 17))))


def summarize(rows):
    index = {(int(r["subject"]), int(r["seed"]), int(r["radius"]), int(r["offset"])):
             int(r["correct"])/int(r["n"]) for r in rows}
    assert len(rows) == len(index) == 10*len(SEEDS)*len(RADII)*len(SHIFTS)
    report = []
    for radius in RADII:
        for group, offsets in (("aligned",[0]),("shifted",SHIFTS[1:]),("extreme",[-16,16])):
            acc = lambda j: np.array([np.mean([index[s,k,j,d] for k in SEEDS for d in offsets])
                                      for s in range(1,11)])*100
            new = acc(radius)
            delta = new - acc(0)
            report.append(dict(radius=radius,ms=radius*1000/256,endpoint=group,
                               accuracy_pct=new.mean(),gain_pp=delta.mean(),sd_gain_pp=delta.std(ddof=1),
                               improved=int((delta>0).sum()),
                               **{f"S{i+1:02}_pct":v for i,v in enumerate(new)}))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--root",type=Path,default=Path("results"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--summarize-only",action="store_true")
    args = p.parse_args()
    dest = args.root/"sweep"
    dest.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        with (dest/"scores.csv").open(newline="") as f:
            csv_write(dest/"summary.csv", summarize(list(csv.DictReader(f))))
        return
    start = time.perf_counter()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    rows = []
    # Use the frozen J=0 and J=8 conditions from the original LOSO run.
    with (args.root/"loso"/"scores.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["arm"] in ("complex","complex_aug"):
                rows.append(dict(r, radius=0 if r["arm"]=="complex" else 8))
    if len(rows) != 540:
        raise ValueError("Full original leave-one-out results are required")
    bank, y = features(args.data,range(1,11),args.device,False,True,bank_offsets=OFFSETS)
    for sid in range(1,11):
        mask = torch.arange(len(y),device=args.device)//720 == sid-1
        assert mask.sum() == 720
        xtrain = torch.index_select(bank,1,torch.where(~mask)[0])
        xtest = torch.index_select(bank[:len(SHIFTS)],1,torch.where(mask)[0])
        for seed in SEEDS:
            for radius in (2,4,16):
                model, _ = train(xtrain,y[~mask],seed,"complex_aug",bank_offsets=OFFSETS,radius=radius)
                scores, _ = measure(model,xtest,y[mask],[sid],"complex_aug",seed)
                rows.extend([dict(r,radius=radius) for r in scores])
        del xtrain, xtest, model
        csv_write(dest/"scores.csv",rows)
        print(f"Fold {sid:2}/10 complete at {time.perf_counter()-start:.1f} s",flush=True)
    csv_write(dest/"summary.csv",summarize(rows))
    meta = dict(seeds=SEEDS, offsets=SHIFTS, radii_samples=RADII, reused=[0,8], new_runs=90,
                torch=torch.__version__, seconds=round(time.perf_counter()-start,1),
                design="Exploratory sensitivity analysis using the original 10 people. No test selection.")
    (dest/"metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()
