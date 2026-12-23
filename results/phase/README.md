# What changes if only phase moves?

Shifting a real window by eight samples removes eight observations at one end and adds eight at the other. To see how much that mattered, I kept the original spectral magnitudes and rotated only the phase. **The gain from uniform ±8 jitter was 4.09 percentage points with the rotation and 4.38 with real crops.** Both comparisons favored jitter for all four participants.

| Test input | No jitter | Uniform ±8 | Change (pp) |
|:--|--:|--:|--:|
| Original window, on time | 89.55% | 89.27% | −0.28 |
| Real crops at eight shifts | 84.76% | 89.15% | +4.38 |
| Phase ramps at eight shifts | 85.33% | 89.41% | +4.09 |
| Random angles shared across electrodes | 85.44% | 88.25% | +2.81 |
| Independent angles for each electrode | 56.12% | 57.38% | +1.26 |

The [summary](summary.csv) averages over S07–S10 and seeds 11, 22 and 33. The shifted rows give equal weight to ±2, ±4, ±8 and ±16 samples. Changes use unrounded accuracies.

## A phase shift with the same magnitude

For offset `d` in samples, I multiplied each normalized complex coefficient from the original window by `exp(+2πi k d / 874)`. The retained FFT bins `k` run from 10 to 119, at frequencies `k × 256 / 874` Hz. A positive offset advances phase. Applying the same rotation at every electrode preserves the phase differences between electrodes.

At zero offset this leaves the input unchanged. Over the eight shifts, predictions for real and rotated inputs [agreed](agreement.csv) 94.78% of the time without jitter and 95.95% with jitter. A phase ramp captures much of the effect of changing the crop, even though it leaves the window edges alone.

## Which phase relationships matter?

I next applied a random angle to each window and frequency bin. When electrodes shared that angle, the phase relationships across frequencies changed but the cross-spectrum between electrodes at each bin stayed intact. With separate angles for every electrode, that relationship disappeared too. The model trained with jitter fell from 88.25% to 57.38% between these two conditions.

That drop suggests the CNN uses relative phase across electrodes. These synthetic inputs come from one fixed set of random angles (seed 20261221), reused across models. The shared condition uses the first electrode’s angles from the independent condition.

## Reproduce

Run from the project root with the ten MAT files in `data/` and a fresh output directory. If `rerun/test/predictions.npz` already exists from a matching run, skip the `run.py` line.

```shell
python -m unittest -v test_phase
python run.py --stage test --data data --out rerun --device cuda
python phase.py --data data --results rerun --device cuda
```

The last command refits both complex CNNs on S01–S06 for each seed. It saves six CPU state dictionaries in `rerun/phase/checkpoints/` for the [timing analysis](../tolerance/README.md). Each loads into `run.network()`. The archived [crop and ramp counts](scores.csv) and [random-angle counts](scramble.csv) are grouped by participant and seed. To rebuild just the summary after a run, use `python phase.py --results rerun --summary-only`.
