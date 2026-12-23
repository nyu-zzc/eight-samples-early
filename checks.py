"""Audit SSVEP results on CPU and create missing derived tables without replacing files."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


HZ = np.array([9.25,11.25,13.25,9.75,11.75,13.75,10.25,12.25,14.25,10.75,12.75,14.75])
OFFSETS = [0,-2,2,-4,4,-8,8,-16,16]
END = {"aligned":[0], "shifted":list(range(1,9)), "extreme":[7,8]}
PEOPLE = list(range(1,11))
SEEDS = [11,22,33]
PAIR = ["complex","complex_aug"]
BASE = ["complex","magnitude","hybrid"]
ARMS = [a+s for a in BASE for s in ("","_aug")]
STAGES = ["dev","test","loso","cca","phase","sweep"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def metadata(folder):
    m = json.loads((folder/"metadata.json").read_text(encoding="utf-8-sig"))
    require(m["offsets"] == OFFSETS and m["seeds"] and len(set(m["seeds"])) == len(m["seeds"]),
            f"{folder}: unexpected offsets or duplicate seeds")
    return m


def table(path, expected, keys, create=False):
    """Compare every field by row key. Open exclusively when creating a new table."""
    if create and not path.exists():
        with path.open("x", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(expected[0]))
            w.writeheader()
            w.writerows(expected)
        print("Created",path)
    rows = read(path)
    key = lambda r: tuple(str(r[k]) for k in keys.split())
    found = {key(r):r for r in rows}
    require(len(rows)==len(found)==len(expected) and found.keys()=={key(r) for r in expected},
            f"{path}: missing, duplicate or unexpected rows")
    for e in expected:
        r = found[key(e)]
        require(r.keys()==e.keys(),f"{path}: column mismatch")
        for k,v in e.items():
            ok = r[k]==v if isinstance(v,str) else abs(float(r[k])-v) < 1e-9
            require(ok,f"{path}: {key(e)} {k} is {r[k]}, expected {v}")


def grid(rows,arms,seeds,ids,offsets=OFFSETS,axis="arm"):
    """Return fractions ordered by condition, seed, participant and offset."""
    cells = {}
    for r in rows:
        k = (str(r[axis]),int(r.get("seed",0)),int(r["subject"]),int(r.get("offset",0)))
        hits = int(r["correct"])
        require(k not in cells and int(r["n"])==720 and 0<=hits<=720, f"Bad count or duplicate {k}")
        require(abs(float(r["accuracy"])-hits/720)<1e-10,f"Inconsistent accuracy at {k}")
        if "offset" in r:
            require(float(r["ms"])==k[3]*1000/256,f"Bad offset conversion at {k}")
        cells[k] = hits/720
    require(len(cells)==len(arms)*len(seeds)*len(ids)*len(offsets),"Incomplete score grid")
    return np.array([[[[cells[str(a),k,s,d] for d in offsets] for s in ids] for k in seeds]
                     for a in arms])


def failures(pred,ids):
    # Two arms × seed × offset × participant × target × trial × window.
    p = pred[:2,:,1:].reshape(2,pred.shape[1],8,len(ids),12,60)
    counts = np.eye(12,dtype=int)[p].sum(axis=(1,2,5))
    n = pred.shape[1]*8*60
    acc = counts.diagonal(axis1=2,axis2=3)/n
    for k in HZ.argsort():
        a,b = acc[:,:,k]
        r = dict(label_0based=k,target_hz=HZ[k],predictions_per_arm=n*len(ids),
                 complex_acc=a.mean(),complex_aug_acc=b.mean(),gain_pp=100*(b-a).mean())
        for j,arm in enumerate(PAIR):
            wrong = counts[j,:,k].sum(axis=0)
            wrong[k] = 0
            winners = sorted(HZ[wrong==wrong.max()]) if wrong.max() else []
            r[arm+"_top_error_hz"] = " / ".join(f"{f:.2f}" for f in winners)
            r[arm+"_top_error_rate"] = wrong.max()/(n*len(ids))
        for s,u,v in zip(ids,a,b):
            r.update({f"s{s}_complex_acc":u,f"s{s}_complex_aug_acc":v,f"s{s}_gain_pp":100*(v-u)})
        yield r


def main_stage(folder,create):
    m = metadata(folder)
    train,ids = (PEOPLE[:4],PEOPLE[4:6]) if folder.name=="dev" else (PEOPLE[:6],PEOPLE[6:])
    require(m["stage"]==folder.name and m["train"]==train and m["evaluation"]==ids,
            f"{folder}: incorrect participant split")
    seeds = m["seeds"]
    x = grid(read(folder/"scores.csv"),ARMS,seeds,ids)
    with np.load(folder/"predictions.npz",allow_pickle=False) as z:
        names = {f"{a}_{s}" for a in ARMS for s in seeds}
        require(set(z.files)==names|{"truth"},"Unexpected prediction archive keys")
        truth = np.tile(np.repeat(np.arange(12),60),len(ids))
        np.testing.assert_array_equal(z["truth"],truth)
        pred = np.array([[z[f"{a}_{k}"] for k in seeds] for a in ARMS])
    require(pred.shape==(6,len(seeds),9,len(truth)) and pred.dtype.kind in "iu"
            and pred.min()>=0 and pred.max()<12, "Invalid label, dtype or prediction shape")
    hits = (pred==truth).reshape(6,len(seeds),9,len(ids),12,15,4)
    np.testing.assert_array_equal(hits.mean(axis=(4,5,6)).swapaxes(-1,-2),x)
    summary, contrasts = [],[]
    for arm,z in zip(ARMS,x):
        for ep,idx in END.items():
            a = z[:,:,idx].mean(-1)
            summary.append(dict(arm=arm,endpoint=ep,accuracy=a.mean(),
                                **{f"subject_{s}":v for s,v in zip(ids,a.mean(0))},
                                **{f"seed_{s}":v for s,v in zip(seeds,a.mean(1))}))
    table(folder/"summary.csv",summary,"arm endpoint")
    for i,arm in enumerate(BASE):
        for ep,idx in {**END,"middle_shifted":END["shifted"]}.items():
            win = slice(1,3) if ep=="middle_shifted" else slice(None)
            a,b = [100*z[:,idx,...,win].mean(axis=(1,3,4,5)) for z in hits[2*i:2*i+2]]
            d = b-a
            contrasts.append(dict(input=arm,endpoint=ep,baseline_pct=a.mean(),augmented_pct=b.mean(),
                                  delta_pp=d.mean(),**{f"S{s:02}_pp":v for s,v in zip(ids,d.mean(0))},
                                  **{f"seed_{s}_pp":v for s,v in zip(seeds,d.mean(1))}))
    table(folder/"contrasts.csv",contrasts,"input endpoint",create)
    table(folder/"failures.csv",list(failures(pred,ids)),"label_0based",create)
    print(folder.name, "verified",pred.size,"predictions and",x.size,"counts")


def loso(folder,create):
    m = metadata(folder)
    arms = ["magnitude",*PAIR]
    require(set(m["models"])==set(arms) and m["seeds"]==SEEDS,"Unexpected LOSO design")
    x = grid(read(folder/"scores.csv"),arms,SEEDS,PEOPLE)
    people, summary = [],[]
    for ep,idx in END.items():
        a = x[...,idx].mean(axis=(1,3))
        d = 100*(a[2]-a[1])
        for i,s in enumerate(PEOPLE):
            people.append(dict(subject=s,endpoint=ep,**dict(zip(arms,a[:,i])),gain_pp=d[i]))
        summary.append(dict(endpoint=ep,n=10,**{k+"_pct":100*v.mean() for k,v in zip(arms,a)},
                            mean_gain_pp=d.mean(),sd_gain_pp=d.std(ddof=1),min_gain_pp=d.min(),
                            max_gain_pp=d.max(),subjects_improved=int((d>1e-10).sum())))
    people.sort(key=lambda r:r["subject"])
    table(folder/"subjects.csv",people,"subject endpoint",create)
    table(folder/"summary.csv",summary,"endpoint",create)
    print("loso verified",x.size,"counts and participant summaries")


def sweep(folder):
    radii = [0,2,4,8,16]
    rows = read(folder/"scores.csv")
    require(all(r["arm"]==PAIR[int(int(r["radius"])!=0)] for r in rows),"Bad sweep arm")
    x = grid(rows,radii,SEEDS,PEOPLE,axis="radius")
    raw = read(folder.parent/"loso"/"scores.csv")
    np.testing.assert_array_equal(x[[0,3]],grid([r for r in raw if r["arm"] in PAIR],PAIR,SEEDS,PEOPLE))
    summary = []
    for i,r in enumerate(radii):
        for ep,idx in END.items():
            acc = 100*x[...,idx].mean(axis=(1,3))
            d = acc[i]-acc[0]
            summary.append(dict(radius=r,ms=r*1000/256,endpoint=ep,accuracy_pct=acc[i].mean(),
                                gain_pp=d.mean(),sd_gain_pp=d.std(ddof=1),improved=int((d>1e-10).sum()),
                                **{f"S{s:02}_pct":v for s,v in zip(PEOPLE,acc[i])}))
    table(folder/"summary.csv",summary,"radius endpoint")
    print("sweep verified",x.size,"counts, reused LOSO conditions and summaries")


def phase(folder):
    raw = read(folder.parent/"test"/"scores.csv")
    original = grid([r for r in raw if r["arm"] in PAIR],PAIR,SEEDS,PEOPLE[6:])
    summary = []
    for file,kinds in [("scores.csv",["crop","ramp"]),("scramble.csv",["shared","independent"])]:
        rows = read(folder/file)
        require({r["intervention"] for r in rows}==set(kinds),"Unknown phase intervention")
        scramble = file=="scramble.csv"
        for kind in kinds:
            x = grid([r for r in rows if r["intervention"]==kind],PAIR,SEEDS,PEOPLE[6:],
                     [0] if scramble else OFFSETS)
            if kind=="crop":
                np.testing.assert_array_equal(x,original)
            if kind=="ramp":
                np.testing.assert_array_equal(x[...,0],original[...,0])
            for ep,idx in ({"scrambled":[0]} if scramble else END).items():
                a,b = x[...,idx].mean(axis=(1,3))
                d = 100*(b-a)
                summary.append(dict(intervention=kind,endpoint=ep,complex=a.mean(),complex_aug=b.mean(),
                                    delta_pp=d.mean(),**{f"subject_{s}_delta_pp":v for s,v in zip(PEOPLE[6:],d)}))
    table(folder/"summary.csv",summary,"intervention endpoint")
    print("phase verified crop counts against test, ramp origin and intervention summaries")


def cca(folder):
    x = grid(read(folder/"scores.csv"),["cca"],[0],PEOPLE)[0,0]
    summary = []
    for name,ids in [("all",PEOPLE),("dev",PEOPLE[4:6]),("test",PEOPLE[6:])]:
        for ep,idx in END.items():
            summary.append(dict(group=name,arm="cca",endpoint=ep,n_subjects=len(ids),
                                accuracy=x[np.array(ids)-1][:,idx].mean()))
    table(folder/"summary.csv",summary,"group endpoint")
    print("cca verified",x.size,"counts and participant-group summaries")


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples from the project directory
  python checks.py --verify-only
  python checks.py --results rerun --stages dev test loso
  python checks.py --results rerun --stages test

After run.py, this creates missing contrasts.csv and failures.csv from the
saved labels and predictions. After loso.py, it creates missing subjects.csv
and summary.csv from scores.csv. Existing tables are always checked in place.
The phase and sweep checks require the matching test and LOSO scores respectively.
Other than dev/test predictions, audits start from counts. No raw EEG is loaded.""")
    p.add_argument("--results",type=Path,default=Path(__file__).resolve().parent/"results",
                   help="Parent of result folders (default: results beside this script)")
    p.add_argument("--stages",choices=STAGES,nargs="+",help="Default: all present stage directories")
    p.add_argument("--verify-only",action="store_true",help="Read only. Fail on a missing derived table.")
    args = p.parse_args()
    stages = args.stages or [s for s in STAGES if (args.results/s).is_dir()]
    if not stages:
        p.error("No stages found. Point --results at the parent of dev, test or loso.")
    for s in stages:
        folder = args.results/s
        if s in ("dev","test","loso"):
            (loso if s=="loso" else main_stage)(folder,not args.verify_only)
        else:
            {"phase":phase,"cca":cca,"sweep":sweep}[s](folder)


if __name__=="__main__":
    main()
