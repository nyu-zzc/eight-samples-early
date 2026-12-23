"""Fixed three-harmonic CCA and a separate, label-informed spectral diagnostic."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import signal, stats

from run import FS, SHIFTS, csv_write, read_trial_tensor

# Acquisition order on the first axis of the 12JFPM EEG array.
HZ = np.array([9.25, 11.25, 13.25, 9.75, 11.75, 13.75,
               10.25, 12.25, 14.25, 10.75, 12.75, 14.75])
HARMONICS = np.arange(1, 4)
TRUTH = np.repeat(np.arange(len(HZ)), 15 * 4)
ENDPOINTS = {"aligned": (0,), "shifted": SHIFTS[1:], "extreme": (-16, 16)}


def basis(x):
    """Orthonormal basis of centered columns, zero-padding rank-deficient inputs."""
    x = np.asarray(x, dtype=np.float64)
    u, singular, _ = np.linalg.svd(x - x.mean(axis=-2, keepdims=True), full_matrices=False)
    threshold = max(x.shape[-2:]) * np.finfo(float).eps * singular[..., :1]
    return u * (singular > threshold)[..., None, :]


def references():
    phase = (2 * np.pi / FS) * HZ[:, None, None] * np.arange(FS)[None, :, None] * HARMONICS
    return basis(np.concatenate([np.cos(phase), np.sin(phase)], axis=-1))


def canonical_scores(crops, ref):
    """Window × target matrix of largest canonical correlations."""
    eeg = basis(crops.transpose(0, 2, 1))
    # Flatten candidate references for a single matrix product, then reshape.
    refs = ref.transpose(1, 0, 2).reshape(FS, -1)
    overlap = (eeg.transpose(0, 2, 1) @ refs).reshape(len(eeg), eeg.shape[2], len(ref), -1)
    overlap = overlap.transpose(0, 2, 1, 3)
    rho = np.linalg.svd(overlap, compute_uv=False)[..., 0]
    if not np.isfinite(rho).all() or rho.max() > 1 + 1e-10:
        raise ValueError("Invalid canonical correlation")
    return rho.clip(0, 1)


def filtered(trials):
    sos = signal.butter(4, (6, 80), btype="bandpass", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, trials, axis=-1).astype(np.float32)


def windows(clean, offset):
    start = 72 + offset
    if not 0 <= start <= clean.shape[-1] - 4 * FS:
        raise ValueError("Window outside recording")
    return (clean[:, :, start:start + 4 * FS].reshape(180, 8, 4, FS)
            .transpose(0, 2, 1, 3).reshape(720, 8, FS))


def contrast_db(crops, labels):
    """Pooled aligned-window harmonic contrast. This uses truth only for diagnosis."""
    x = crops.astype(np.float64)
    # Quarter-Hz frequency samples by zero-padding. The one-second resolution is unchanged.
    power = np.abs(np.fft.rfft(x - x.mean(-1, keepdims=True), n=4*FS, axis=-1))**2
    power = power.mean(axis=1)
    bins = np.rint(4 * HZ[labels, None] * HARMONICS).astype(int)
    target = power[np.arange(len(crops))[:, None], bins].mean()
    near = bins[:, :, None] + np.array([-8, -4, 4, 8])
    background = power[np.arange(len(crops))[:, None, None], near].mean()
    if min(target, background) <= 0:
        raise ValueError("No measurable spectral energy")
    return 10 * np.log10(target / background)


def group(sid):
    return "train" if sid <= 4 else "dev" if sid <= 6 else "test"


def evaluate(data):
    ref = references()
    rows, diagnostics = [], []
    for sid in range(1, 11):
        clean = filtered(read_trial_tensor(data, sid, False))
        rates = {}
        for offset in SHIFTS:
            x = windows(clean, offset)
            pred = canonical_scores(x, ref).argmax(axis=-1)
            hits = (pred == TRUTH)
            rates[offset] = hits.mean()
            rows.append(dict(subject=sid, split=group(sid), arm="cca", offset=offset,
                             ms=1000*offset/FS, n=len(hits), correct=int(hits.sum()),
                             accuracy=rates[offset]))
        proxy = contrast_db(windows(clean, 0), TRUTH)
        counts = {"cca_" + name: np.mean([rates[o] for o in offsets])
                  for name, offsets in ENDPOINTS.items()}
        diagnostics.append(dict(subject=sid, split=group(sid), snr_proxy_db=proxy, **counts))
        print(f"S{sid:02d} shifted {counts['cca_shifted']:.3%}, contrast {proxy:.3f} dB", flush=True)
    return rows, diagnostics


def join_loso(quality, path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        data = [r for r in csv.DictReader(f) if r["endpoint"] == "shifted"]
    scores = {int(row["subject"]): row for row in data}
    if len(data) != 10 or set(scores) != set(range(1, 11)):
        raise ValueError("Expected one shifted LOSO record per participant")
    for row in quality:
        record = scores[row["subject"]]
        for key in ("magnitude", "complex", "complex_aug", "gain_pp"):
            row["loso_" + key] = float(record[key])


def rank_summary(quality):
    x = [r["snr_proxy_db"] for r in quality]
    rows = []
    for key in quality[0]:
        if key.startswith(("cca_", "loso_")):
            y = [r[key] for r in quality]
            rows.append(dict(metric=key, n=len(x), spearman_rho=stats.spearmanr(x, y).statistic))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results/cca"))
    p.add_argument("--loso", type=Path, help="Optional LOSO subjects.csv for descriptive associations")
    args = p.parse_args()
    scores, quality = evaluate(args.data)
    if args.loso:
        join_loso(quality, args.loso)
    args.out.mkdir(exist_ok=True, parents=True)
    csv_write(args.out / "scores.csv", scores)
    csv_write(args.out / "quality.csv", quality)
    csv_write(args.out / "associations.csv", rank_summary(quality))
    means = []
    for title, ids in [("all", range(1,11)), ("dev", (5,6)), ("test", range(7,11))]:
        for name in ENDPOINTS:
            rates = [r["cca_" + name] for r in quality if r["subject"] in ids]
            means.append(dict(group=title, arm="cca", endpoint=name,
                              n_subjects=len(rates), accuracy=np.mean(rates)))
    csv_write(args.out / "summary.csv", means)


if __name__ == "__main__":
    main()
