"""Check the tables and the S09 example against the saved counts and predictions."""
import csv
import json
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "results"
ADAPT = ROOT / "adaptive" / "results"


def scores(path):
    with (path / "scores.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def accuracy(rows, arm, offsets):
    cases = [r for r in rows if r["arm"] == arm and int(r["offset"]) in offsets]
    return 100 * sum(int(r["correct"]) for r in cases) / sum(int(r["n"]) for r in cases)


def check_tables():
    paper = (ROOT / "report" / "paper.md").read_text(encoding="utf-8-sig")
    tables = {}
    for i, block in enumerate(re.findall(r"(?m)(?:^\|.*\|\n)+", paper), 1):
        tables[i] = [[s.strip() for s in row.strip("|").split("|")]
                     for row in block.splitlines()[2:]]
    assert [len(tables[i]) for i in range(1,5)] == [4, 4, 5, 5]
    test, folds, sweep = [scores(MAIN / folder) for folder in ('test','loso','sweep')]
    with (ADAPT / "example.csv").open(encoding="utf-8-sig", newline="") as f:
        trace = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    assert len(trace) == 4 and sorted(r["chosen"] for r in trace) == sorted(r["shuffled"] for r in trace)
    signed = lambda n: f"{n:+d}".replace("-", "−")
    with np.load(ADAPT / "test" / "draws.npz") as src, np.load(ADAPT / "batch" / "draws.npz") as dst:
        for cells, r in zip(tables[1], trace):
            assert (r["seed"], r["epoch"], r["batch"]) == (11, 4, 23)
            i = r["window"]
            assert r["chosen"] == src["0_radius16_11"][3,i] and r["shuffled"] == dst["11"][3,i]
            assert abs(r["hardest"]) in (0, r["inner"], r["outer"])
            assert r["radius"] == (0 if r["hardest"] == 0 else 8 if abs(r["hardest"]) <= 8 else 16)
            assert abs(r["chosen"]) <= r["radius"]
            assert cells == [str(i), f"0, ±{r['inner']}, ±{r['outer']}", signed(r['hardest']),
                             "±" + str(r["radius"]), signed(r['chosen']), signed(r['shuffled'])]

    def row(t, i, values, delta=None):
        cells = ["—" if v is None else f"{v:.2f}" for v in values]
        cells += ["—" if delta is None else f"{delta:+.2f}".replace("-", "−")]
        assert tables[t][i][1:] == cells, (t, tables[t][i], cells)

    zero, inner, outer = {0}, {-8,-4,-2,2,4,8}, {-16,16}
    shifts = inner | outer
    for i, arm in enumerate(("magnitude","complex","hybrid")):
        v = [accuracy(test, a, offsets) for offsets in (zero,shifts) for a in (arm,arm+"_aug")]
        row(2,i,v,v[3]-v[2])
    cca = [r for r in scores(MAIN / "cca") if r["split"]=="test"]
    row(2,3,[accuracy(cca,"cca",zero),None,accuracy(cca,"cca",shifts),None])
    for i, radius in enumerate((0,2,4,8,16)):
        data = [r for r in sweep if int(r["radius"])==radius]
        v = [accuracy(data,"complex_aug" if radius else "complex",d) for d in (zero,shifts,outer)]
        row(3,i,v,v[1]-accuracy(folds,"complex",shifts) if i else None)
    extra = scores(ADAPT / "test") + scores(ADAPT / "batch")
    for i, arm in enumerate(("fixed8","radius8","fixed16","radius16","batch_replay")):
        v = [accuracy(extra,arm,d) for d in (zero,inner,outer,shifts)]
        row(4,i,v,v[-1]-accuracy(extra,"fixed8",shifts) if i else None)
    print("Table 1 matches the archived training offsets. Tables 2–4 match the score files.")


def check_trial():
    meta = json.loads((MAIN / "test" / "metadata.json").read_text())
    # Person S09, acquisition label 7 (12.25 Hz), fifth stored trial.
    subject = meta["evaluation"].index(9)
    idx = np.ravel_multi_index((subject, 7, 4, 0), (4,12,15,4))
    with np.load(MAIN / "test" / "predictions.npz") as p:
        assert p["truth"][idx+3] == p["truth"][idx+1] == 7
        for arm, expected, count in (("complex",[7,4,7],323), ("complex_aug",[7,7,10],336)):
            pred = np.stack([p[f"{arm}_{s}"] for s in meta["seeds"]])
            early = meta["offsets"].index(-8)
            labels = pred[:,[0,early,0],[idx+3,idx+3,idx+1]]
            np.testing.assert_array_equal(labels, np.tile(expected,(len(meta["seeds"]),1)))
            targets = pred[:,1:].reshape(len(pred),8,4,12,15,4)[:,:,subject,7]
            assert targets.size == 1440 and (targets==4).sum() == count
            print(f"S09, {arm}: 12.25 Hz called 11.75 Hz on {count}/{targets.size} shifted inputs.")


if __name__ == "__main__":
    check_tables()
    check_trial()
