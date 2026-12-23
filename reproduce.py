"""Verify the bundled results, or rerun the SSVEP study in a fresh directory."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent


def verification(root):
    yield ("Audit saved predictions, counts and summaries", "checks.py", "--results", root,
           "--verify-only", "--stages", "dev", "test", "loso", "cca", "phase", "sweep")
    yield ("Verify paired error counts", "paired.py", "--results", root, "--verify-only")
    yield ("Check timing probabilities and weighted scores", "tolerance.py",
           "--results", root, "--verify-only")


def adaptive_audit(folder, reference):
    return ("Verify adaptive predictions, fixed baselines and shuffle controls",
            "adaptive/audit.py", "--batch", "--results", folder, "--reference", reference)


def adaptive_experiment(root, data, device):
    folder = root/"adaptive"/"results"
    inputs = ["--data", data]
    if device:
        inputs.extend(["--device", device])
    # The main run has already fetched and checked the ten subject files.
    yield ("Compare fixed and adaptive jitter", "adaptive/adaptive.py", *inputs,
           "--out", folder, "--sweep", root/"sweep"/"scores.csv")
    yield ("Shuffle within each minibatch and check the replay", "adaptive/batch_control.py",
           *inputs, "--results", folder)
    yield ("Replay five within-batch permutations per subject and seed", "adaptive/loso_replay.py",
           *inputs, "--results", folder)
    yield adaptive_audit(folder, root)
    yield ("Summarize adaptive comparisons", "adaptive/summarize.py", "--results", folder)
    yield ("Separate range and assignment effects", "adaptive/matching.py", "--results", folder)
    yield ("Render adaptive figures", "adaptive/plot.py", "--results", folder,
           "--out", root/"adaptive"/"figures")


def experiment(root, data, device, download):
    inputs = ["--data", data]
    compute = ["--device", device] if device else []
    fetch = ["--download"] if download else []
    for stage in ("dev", "test"):
        yield (f"Train and evaluate six CNN variants ({stage})", "run.py",
               "--stage", stage, "--out", root, *inputs, *compute, *fetch)
    yield ("Run leave-one-subject-out evaluation", "loso.py",
           "--out", root/"loso", *inputs, *compute)
    yield ("Create contrasts, error tables and LOSO summary", "checks.py",
           "--results", root, "--stages", "dev", "test", "loso")
    yield ("Count corrected and introduced errors", "paired.py", "--results", root)
    yield ("Evaluate three-harmonic CCA and spectral contrast", "cca.py", *inputs,
           "--loso", root/"loso"/"subjects.csv", "--out", root/"cca")
    yield ("Compare training offset ranges", "sweep.py", "--root", root, *inputs, *compute)
    yield ("Measure phase sensitivity and save checkpoints", "phase.py",
           "--results", root, *inputs, *compute)
    yield ("Evaluate all 33 offsets and timing spreads", "tolerance.py",
           "--results", root, *inputs, *compute)
    yield ("Extract example EEG traces and spectra", "signals.py", "--out", root/"signal", *inputs)
    yield from verification(root)
    yield ("Render figures", "figures.py", "--results", root, "--out", root/"figures")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples
  python reproduce.py
  python reproduce.py --all
  python reproduce.py --all --train --download --out rerun --device cuda
  python reproduce.py --train --download --out rerun --device cuda
  python reproduce.py --train --data data --out rerun_cpu --device cpu
  python reproduce.py --train --dry-run

Without --train, verification reads the bundled results and requires no EEG files.
Training uses the current Python environment. Relative input and output paths
are resolved from your working directory. Outputs go into a new or empty folder.
Downloads occur only with --train --download. Keep data/s1.mat through data/s10.mat
locally for an offline run. Each step stops on failure and keeps partial results.
With --all, the follow-up uses the new sweep and writes to OUT/adaptive/.""")
    parser.add_argument("--all", action="store_true", help="Include adaptive jitter and shuffle controls")
    parser.add_argument("--train", action="store_true", help="Run training, checks and figures")
    parser.add_argument("--data", type=Path, help="EEG directory for training (default: data)")
    parser.add_argument("--download", action="store_true", help="Fetch missing EEG files during training")
    parser.add_argument("--out", type=Path, help="Fresh training output directory (default: rerun)")
    parser.add_argument("--device", choices=("cuda","cpu"), help="Default: CUDA when available, else CPU")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running or writing")
    args = parser.parse_args()
    if args.train:
        data = (args.data or Path("data")).expanduser().resolve()
        root = (args.out or Path("rerun")).expanduser().resolve()
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            parser.error(f"Choose a new or empty --out directory. Existing content at {root}")
        if not args.dry_run and not args.download:
            missing = [f"s{i}.mat" for i in range(1,11) if not (data/f"s{i}.mat").is_file()]
            if missing:
                parser.error(f"Missing from {data}: {', '.join(missing)}. Specify --data or --download.")
        steps = list(experiment(root, data, args.device, args.download))
        if args.all:
            steps.extend(adaptive_experiment(root, data, args.device))
    else:
        if args.data or args.download or args.out or args.device:
            parser.error("--data, --download, --out and --device require --train")
        root = HERE/"results"
        steps = list(verification(root))
        if args.all:
            folder = HERE/"adaptive"/"results"
            steps.append(adaptive_audit(folder, root))
            for script in ["loso_replay", "matching"]:
                steps.append((f"Verify {script}", f"adaptive/{script}.py", "--results", folder, "--verify-only"))

    if not args.dry_run:
        for _,script,*_args in steps:
            if not (HERE/script).is_file():
                parser.error(f"Missing project script: {HERE/script}")
        if args.train:
            root.mkdir(parents=True,exist_ok=True)
    started = time.monotonic()
    for i,(title,script,*params) in enumerate(steps,1):
        cmd = [sys.executable, "-B", "-u", str(HERE/script), *map(str,params)]
        print(f"[{i}/{len(steps)}] {title}", flush=True)
        if args.dry_run:
            print(subprocess.list2cmdline(cmd) if sys.platform=="win32" else shlex.join(cmd))
            continue
        try:
            subprocess.run(cmd, check=True, cwd=HERE)
        except subprocess.CalledProcessError as exc:
            raise SystemExit(f"Stopped at {script} (exit {exc.returncode}). See the error above.") from exc
    if not args.dry_run:
        print(f"Completed in {time.monotonic()-started:.1f} s. Verified results at {root}")


if __name__ == "__main__":
    main()
