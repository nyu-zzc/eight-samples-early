# Where the 4.38 points come from

Each of the four test participants contributed 12 targets × 15 trials × 4 one-second windows, or 720 windows per offset. Matching the two complex CNNs on participant, window, offset and seed gives 4 × 720 × 8 × 3 = **69,120 paired decisions**. The eight offsets and three seeds reuse the same recordings.

The [paired counts](test/changes.csv) show 4,573 cases where jitter corrected an error and 1,543 where it introduced one. The difference is 3,030 extra correct predictions, or 100 × 3,030 / 69,120 = **4.38 percentage points**.

At zero offset the group lost just 0.28 points. S09 accounts for that loss. Jitter corrected 48 errors and introduced 116 for S09, a net loss of 68 out of 2,160 (−3.15 points). Together the other three participants gained 44 correct predictions.

## Order of analysis

1. I compared three input representations with and without jitter on [S05–S06](dev/summary.csv) after training on S01–S04. Shifted accuracy with complex inputs rose from 66.56% to 71.53%. This pilot helped me choose the project.
2. Following the [pilot protocol](../protocol.md), I reinitialized each model and trained on S01–S06. The [primary test](test/contrasts.csv) used S07–S10. It also tracked performance on time and at ±16 samples, twice the largest training offset.
3. I checked the middle two windows separately and examined [which targets were confused](test/failures.csv). I chose S09 as an example after seeing its on-time loss. The [leave-one-person-out analysis](loso/subjects.csv) then rotated through all ten people, training on the other nine each time.
4. The follow-ups compared [CCA and spectral contrast](cca/README.md), [jitter ranges](sweep/summary.csv), [phase changes at fixed magnitude](phase/README.md) and [33 possible start times](tolerance/README.md). The [adaptive experiment](../adaptive/README.md) came last and used ten paired training seeds on S07–S10.
5. I later extended the [minibatch replay](../adaptive/loso_replay.py) to ten folds with five permutations per seed, adding 150 fits. Each of the 153,000 minibatches kept its exact shift counts and the first three epoch losses matched in all fits. See the [per-fit checks](../adaptive/results/loso_replay/checks.csv) and the [range and matching contrasts](../adaptive/results/matching.csv).

## From a recording to a prediction

[run.py](../run.py) applies a fourth-order 6–80 Hz Butterworth filter forward and backward to each full trial. At 256 Hz, the four nominal start indices are 72, 328, 584 and 840. A negative offset moves the crop earlier. Each crop uses 256 consecutive samples from all eight electrodes.

The code zero-pads each crop to 874 samples, takes the real-input FFT and keeps bins 10 through 119. It divides the complex coefficients by their root mean square over all channels and retained bins, with `1e-10` added before the square root. The CNN combines electrodes with an 8 × 1 convolution and neighboring frequency bins with a 1 × 7 convolution. A linear layer produces 12 class scores. The network has 22,220 trainable parameters.

In [predictions.npz](test/predictions.npz), `truth` contains one label per window. Each model array, such as `complex_aug_11`, has nine rows of offsets and 2,880 columns of windows. [metadata.json](test/metadata.json) gives the row order, participant split and training losses. Columns follow participant, acquisition label, trial and window position, with position changing fastest. The [acquisition order](cca/README.md) differs from ascending frequency.

[scores.csv](test/scores.csv) has one row per participant, model, seed and offset. [summary.csv](test/summary.csv) averages the corresponding accuracies. Accuracy fields are fractions unless marked `_pct`. Fields marked `_pp` are differences in percentage points calculated before rounding.

## Check the numbers

From the project root, these commands use NumPy to read the stored predictions and score tables.

```shell
python checks.py --verify-only
python paired.py --verify-only
python adaptive/audit.py --batch --details
python adaptive/loso_replay.py --results adaptive/results --verify-only
python adaptive/matching.py --verify-only
```

With the full [environment](../README.md#reproduce-the-results), `python reproduce.py --all` also checks the timing calculations. For a fresh run, use an empty directory.

```shell
python reproduce.py --all --train --download --out rerun --device cuda
```

Compare `rerun/test/contrasts.csv` with [the archived contrasts](test/contrasts.csv) and `rerun/adaptive/results/contrasts.csv` with [the adaptive contrasts](../adaptive/results/contrasts.csv). The runner writes figures under `rerun/figures` and `rerun/adaptive/figures`. Individual scripts often default to the original results directory. The examples in the analysis notes use separate destinations.

## Rerun of the original study before the five-replay extension

On 22 December 2026 I reran all 19 steps from the ten local recordings on the reference RTX 5070 Ti. Training, analysis and plotting took 919 seconds. Across the main and adaptive experiments, all 2,786,400 saved classifications matched the original outputs. The six model state dictionaries, offset draws and score tables also matched. Elapsed times varied between runs.

To check the example and numerical tables in the paper against the archive, run `python report/check.py` from the project root.
