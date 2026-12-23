# How much timing error makes jitter worthwhile?

With an assumed timing error of 8 ms standard deviation, uniform ±8 jitter helped the group by 1.31 percentage points. For S09 it still cost 0.67 points. At 12 ms both benefited. I chose S09 after seeing the largest on-time loss in the [original comparison](../test/changes.csv).

The main experiment gives eight nonzero shifts equal weight. Here I allowed starts to land on time as well, and made small errors more likely than large ones. The accuracies come from the recordings. The probabilities describe hypothetical clocks.

| Assumed SD (ms) | Group, no jitter | Group, uniform ±8 | Change (pp) | S09, no jitter | S09, uniform ±8 | Change (pp) |
|--:|--:|--:|--:|--:|--:|--:|
| 0 | 89.55% | 89.27% | −0.28 | 92.73% | 89.58% | −3.15 |
| 2 | 89.44% | 89.39% | −0.05 | 92.50% | 89.75% | −2.75 |
| 4 | 89.19% | 89.50% | +0.31 | 92.06% | 89.87% | −2.18 |
| 8 | 88.26% | 89.57% | +1.31 | 90.58% | 89.91% | −0.67 |
| 12 | 87.23% | 89.57% | +2.34 | 88.93% | 89.86% | +0.93 |
| 16 | 86.40% | 89.53% | +3.13 | 87.54% | 89.73% | +2.19 |
| 24 | 85.36% | 89.35% | +3.99 | 85.66% | 89.35% | +3.68 |
| 32 | 84.84% | 89.17% | +4.34 | 84.59% | 88.96% | +4.36 |
| 48 | 84.37% | 88.91% | +4.54 | 83.54% | 88.39% | +4.85 |

## From milliseconds to expected accuracy

At 256 Hz one sample lasts 3.90625 ms. For each row I assumed a Gaussian timing error centered at zero with the standard deviation shown. Divide the error by 3.90625, round to the nearest sample and clip to −16 through +16. Positive shifts mean later starts. A standard deviation of zero places all the weight at the nominal start.

For each interior offset `d`, [tolerance.py](../../tolerance.py) integrates the Gaussian probability from `(d − 0.5) × 3.90625` to `(d + 0.5) × 3.90625` ms. The two endpoints include the full tails beyond ±15.5 samples. Clipping matters most in the last row. With an assumed spread of 48 ms, the endpoints carry 20.72% of the weight and the realized standard deviation is 39.87 ms.

I multiplied the [measured accuracy](scores.csv) at each of the 33 starts by its [probability](weights.csv) and summed to get [expected accuracy by participant and seed](expected.csv). The [summary](summary.csv) averages over seeds 11, 22 and 33, then equally over S07–S10. Each pair of models uses the same probabilities. Differences use unrounded values.

## Reproduce

Run `python tolerance.py --verify-only` from the project root to check the archived tables without EEG files. To repeat inference, first follow the [phase instructions](../phase/README.md#reproduce) to produce the six checkpoints and the original nine-offset predictions under `rerun/`. Use the same device for both steps.

```shell
python -m unittest -v test_tolerance
python tolerance.py --data data --results rerun --device cuda
python tolerance.py --results rerun --verify-only
```

The inference step uses the S07–S10 recordings in `data/`. It checks each prediction at the nine shared offsets against the original run and records the match counts in [agreement.csv](agreement.csv).
