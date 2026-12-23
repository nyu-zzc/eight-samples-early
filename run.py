"""Offline, cross-subject 12-target SSVEP decoding with real timing offsets."""
import argparse
import csv
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from scipy import fft, io, signal
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
SHIFTS = (0, -2, 2, -4, 4, -8, 8, -16, 16)
TRAIN_SHIFTS = tuple(range(-8, 9))
ALL = tuple(dict.fromkeys(SHIFTS + TRAIN_SHIFTS))
SEEDS = (11, 22, 33)
ARMS = ("complex", "complex_aug", "magnitude", "magnitude_aug", "hybrid", "hybrid_aug")
FS = 256
EPOCHS = 20


def read_trial_tensor(folder, subject, download):
    name = f"s{subject}.mat"
    sources = json.loads((HERE / "sources.json").read_text(encoding="utf-8-sig"))
    item = next(v for v in sources if v["name"] == name)
    p = folder / name
    if download and not p.exists():
        folder.mkdir(exist_ok=True, parents=True)
        url = f"https://raw.githubusercontent.com/mnakanishi/12JFPM_SSVEP/master/data/{name}"
        urllib.request.urlretrieve(url, p)
    blob = p.read_bytes()
    digest = hashlib.sha1(f"blob {len(blob)}\x00".encode() + blob).hexdigest()
    if digest != item["sha"]:
        raise ValueError(f"File differs from the dataset manifest: {p}")
    raw = io.loadmat(p, variable_names=["eeg"])["eeg"]
    assert raw.shape == (12, 8, 1114, 15) and np.isfinite(raw).all()
    return raw.transpose(0, 3, 1, 2).reshape(180, 8, 1114)


def features(folder, ids, device, download, training, *, bank_offsets=None):
    """Return normalized coefficients [offset, window, channel, bin] and labels."""
    sos = signal.butter(4, (6, 80), btype="bandpass", fs=FS, output="sos")
    shifts = (ALL if training else SHIFTS) if bank_offsets is None else bank_offsets
    bank = torch.empty((len(shifts), len(ids)*720, 8, 110), device=device, dtype=torch.complex64)
    for index, subject in enumerate(ids):
        eeg = read_trial_tensor(folder, subject, download)
        clean = signal.sosfiltfilt(sos, eeg, axis=-1).astype(np.float32)
        for j, s in enumerate(shifts):
            start = 72 + s
            assert 0 <= start and start + 4*FS <= clean.shape[-1]
            crops = clean[:, :, start:start+4*FS].reshape(180, 8, 4, FS).transpose(0, 2, 1, 3)
            coef = fft.rfft(crops.reshape(-1, 8, FS), n=874, axis=-1)[..., 10:120].copy()
            coef /= np.sqrt(np.mean(np.abs(coef)**2, axis=(1,2), keepdims=True) + 1e-10)
            bank[j, index*720:(index+1)*720] = torch.from_numpy(coef)
    labels = torch.arange(12, device=device).repeat_interleave(15*4).repeat(len(ids))
    return bank, labels


def channels(z, arm):
    zero = torch.zeros_like(z.real)
    if arm.startswith("complex"):
        fields = (z.real, z.imag, zero)
    elif arm.startswith("magnitude"):
        fields = (zero, zero, z.abs())
    else:
        fields = (z.real, z.imag, z.abs())
    return torch.stack(fields, dim=1)


def network():
    return nn.Sequential(
        nn.Conv2d(3, 16, (8, 1), bias=False), nn.BatchNorm2d(16), nn.ReLU(),
        nn.Dropout(0.2), nn.Conv2d(16, 16, (1, 7), bias=False),
        nn.BatchNorm2d(16), nn.ReLU(), nn.Flatten(), nn.Dropout(0.45),
        nn.Linear(16*104, 12),
    )


def train(bank, labels, seed, arm, *, bank_offsets=ALL, radius=8):
    device = bank.device
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed + 505)
    if radius < 0 or bank_offsets[0] != 0:
        raise ValueError("A nonnegative radius and zero-offset first plane are required")
    slots = torch.tensor([bank_offsets.index(s) for s in range(-radius, radius+1)], device=device)
    model = network().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    history = []
    for epoch in range(EPOCHS):
        total = torch.zeros((), device=device)
        for idx in torch.randperm(len(labels), device=device, generator=rng).split(128):
            # Draw also in control runs so batch order is identical across arms.
            choices = slots[torch.randint(len(slots), idx.shape, generator=rng, device=device)]
            z = bank[choices, idx] if arm.endswith("_aug") else bank[0, idx]
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(channels(z, arm)), labels[idx])
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        sch.step()
        history.append(float(total.item()/len(labels)))
    return model.eval(), history


@torch.inference_mode()
def measure(model, bank, labels, ids, arm, seed):
    rows, preds = [], []
    for j, offset in enumerate(SHIFTS):
        logits = torch.cat([model(channels(z, arm)) for z in bank[j].split(512)])
        pred = logits.argmax(1)
        preds.append(pred.cpu().numpy().astype(np.uint8))
        correct = (pred == labels).reshape(len(ids), 12, 15, 4).cpu().numpy()
        for sid, hits in zip(ids, correct):
            rows.append(dict(seed=seed, subject=sid, arm=arm, offset=offset,
                             ms=offset*1000/FS, n=hits.size, correct=int(hits.sum()),
                             accuracy=float(hits.mean())))
    return rows, np.stack(preds)


def csv_write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(rows, ids, seeds):
    keys = {(r["seed"], r["arm"], r["subject"], r["offset"]) for r in rows}
    expected = {(k, a, s, d) for k in seeds for a in ARMS for s in ids for d in SHIFTS}
    if keys != expected or len(keys) != len(rows):
        raise ValueError("Incomplete or duplicated evaluation grid")
    summary = []
    for arm in ARMS:
        for endpoint, subset in [("aligned",[0]), ("shifted",SHIFTS[1:]), ("extreme",[-16,16])]:
            def value(sid, seed):
                return np.mean([r["accuracy"] for r in rows if r["arm"]==arm and
                                r["subject"]==sid and r["seed"]==seed and r["offset"] in subset])
            a = np.array([[value(s, seed) for seed in seeds] for s in ids])
            summary.append(dict(arm=arm, endpoint=endpoint, accuracy=a.mean(),
                                **{f"subject_{s}": v for s,v in zip(ids, a.mean(1))},
                                **{f"seed_{s}": v for s,v in zip(seeds, a.mean(0))}))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--download", action="store_true")
    p.add_argument("--stage", choices=["dev", "test"], default="dev")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = p.parse_args()
    if len(args.seeds) != len(set(args.seeds)):
        p.error("Each seed must be distinct")
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    tick = time.perf_counter()
    tr, ev = ([1,2,3,4],[5,6]) if args.stage=="dev" else (list(range(1,7)), [7,8,9,10])
    assert not set(tr).intersection(ev)
    out = args.out / args.stage
    out.mkdir(parents=True, exist_ok=True)
    a,b = features(args.data, tr, args.device, args.download, True)
    c,d = features(args.data, ev, args.device, args.download, False)
    print("Prepared", tr, ev, round(time.perf_counter()-tick, 2), flush=True)
    rows, saved, logs = [], {}, {}
    for seed in args.seeds:
        for arm in ARMS:
            model, losses = train(a,b,seed,arm)
            measures, preds = measure(model,c,d,ev,arm,seed)
            rows.extend(measures)
            saved[f"{arm}_{seed}"] = preds
            logs[f"{arm}_{seed}"] = losses
            aligned, shifted = [np.mean([r["accuracy"] for r in measures if (r["offset"]==0)==flag])
                                for flag in (True, False)]
            print(seed, arm, "aligned/shifted", round(aligned,4), round(shifted,4),
                  round(time.perf_counter()-tick, 2), flush=True)
        csv_write(out/"scores.csv", rows)
    csv_write(out/"summary.csv",summarize(rows,ev,args.seeds))
    np.savez_compressed(out/"predictions.npz", truth=d.cpu().numpy().astype(np.uint8), **saved)
    meta = dict(stage=args.stage, train=tr, evaluation=ev, seeds=args.seeds, offsets=SHIFTS,
                epochs=EPOCHS, device=torch.cuda.get_device_name() if args.device=="cuda" else "cpu",
                torch=torch.__version__, params=sum(p.numel() for p in model.parameters()),
                elapsed_s=round(time.perf_counter()-tick,2), train_nll=logs)
    (out/"metadata.json").write_text(json.dumps(meta,indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
