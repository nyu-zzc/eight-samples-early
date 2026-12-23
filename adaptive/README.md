# Should every EEG window get the same amount of jitter?

In the [main experiment](../README.md), a training window could start anywhere from eight samples early to eight samples late. I tried letting the CNN widen or narrow that interval for each window, depending on which start times it found difficult.

With a limit of 16 samples, the adaptive rule produced 382 extra correct predictions over uniform ±8 on S07–S10. **360 of the 382 came from the two largest shifts**, beyond the ±8 training range. The comparison with uniform ±16 tells a different story. Across ten leave-one-person-out folds, just three correct predictions separated the two ±16 rules.

![Comparison of uniform and adaptive jitter across start times and participants](figures/adaptive.png)

## Reassigning the same shifts in ten folds

The adaptive sampler changes both the mix of shifts and which window gets each shift. To separate these effects, I reran each of the 30 leave-one-subject-out fits with [five different within-batch permutations](results/loso_replay/metadata.json). I fixed the initialization, minibatch order, dropout stream and the first three training epochs. Each later minibatch kept its exact counts of all 33 signed offsets. Only the assignment to windows changed.

![Training range, matching and individual replay results](figures/matching.png)

Panel **a** compares three pairs on S07–S10. The bars show smaller test shifts (±2, ±4 and ±8) and the largest shifts (±16). Widening uniform jitter from ±8 to ±16 gained 352 correct decisions at the extremes but lost 244 at smaller shifts. At the same ±16 limit, adaptive sampling gained 8 at the extremes and 266 at smaller shifts. Preserving the pairing against the batch shuffle gained 55 and 155 respectively.

Panel **b** uses ten folds. The five points per person compare the adaptive rule with each replay schedule, averaging three paired training seeds. The diamonds average those five differences. S09 was the only person who scored higher after every shuffle.

| Difference in shifted accuracy | Smaller shifts (pp) | ±16 only (pp) | All eight shifts (pp) |
|:--|--:|--:|--:|
| Shuffle minus uniform ±16 | +0.017 | −0.269 | −0.054 |
| Adaptive minus shuffle | +0.037 | +0.097 | +0.052 |
| Adaptive minus uniform ±16 | +0.055 | −0.171 | −0.002 |

Each row uses the [unrounded counts](results/matching.csv). I averaged the five replays before tallying wins across people. The ten held-out people are the same throughout. The five overall gains over shuffling ran from +0.042 to +0.073 points. The uniform comparison ended three correct decisions ahead of the adaptive rule, out of 172,800. The mean conceals 71 extra correct decisions for the adaptive rule at smaller shifts and 74 fewer at ±16.

## How the model picks a range

“Fixed” in the result files refers to the width. The offset itself changes for every training example each epoch. For the adaptive rules, I first trained for three epochs with uniform jitter. From epoch four onward, I used the previous epoch’s model to try five starts for each training window.

For example, with a limit of 16, the five starts might be −12, −3, 0, +3 and +12 samples. Suppose +3 gives the highest loss for the correct label. The **radius** rule then draws a fresh offset between −8 and +8. The **target** rule uses +3 itself. Both rules use a full-range uniform draw 25% of the time. The [plan](protocol.md) gives the sampling and tie rules.

On [S05–S06](results/selection.json), radius beat target at both limits (71.52% vs 71.02% at ±8 and 72.14% vs 71.61% at ±16). That made radius ±16 the main adaptive candidate. Uniform ±16 scored 72.25% on those same participants.

The [training records](results/training.csv) show what changed after refitting on S01–S06. With a limit of 16, adaptive training used the nominal start 12.36% of the time, compared with 3.01% for uniform jitter. The mean absolute offset fell from 8.25 to 6.54 samples. The five extra forward passes per window raised median fit time from 1.054 to 1.242 seconds on the reference GPU. Uniform ±8 took 1.079 seconds. These times exclude feature preparation and evaluation. All runs used the same 22,220-parameter CNN at inference.

## Accuracy by training rule

| Training rule | On time | ±2, ±4, ±8 | ±16 only | All shifts | All shifts, ten folds |
|:--|--:|--:|--:|--:|--:|
| Uniform ±4 | 90.30 | 88.69 | 86.86 | 88.24 | 78.98 |
| Uniform ±8 | 89.60 | 89.41 | 88.02 | 89.06 | 79.51 |
| Adaptive ±8 | 89.90 | 89.44 | 88.00 | 89.08 | 79.57 |
| Uniform ±16 | 89.26 | 89.27 | 88.63 | 89.11 | 79.77 |
| Adaptive ±16 | 89.51 | 89.42 | 88.64 | 89.23 | 79.77 |
| Shuffle within epoch | 89.40 | 89.30 | 88.44 | 89.08 | 79.56 |
| Shuffle within minibatch | 89.49 | 89.33 | 88.55 | 89.14 | 79.72 |

[Accuracies](results/means.csv) are percentages. The last cell uses the [five-replay extension](results/loso_replay/scores.csv). The first four columns use S07–S10 and ten paired seeds (11, 22, …, 110). This explains why uniform ±8 scores 89.06% here. With just the original three seeds, it scores 89.15% and adaptive ±16 scores 89.41%. The last column rotates the held-out person through all ten participants with seeds 11, 22 and 33. Those training sets overlap and include people from the earlier pilot.

### Where the differences came from

Against uniform ±8, adaptive ±16 gained 0.166 percentage points under shifts and lost 0.094 on time. All four [participants](results/by_unit.csv) and eight of ten seeds improved under shifts. Of the 230,400 paired decisions (4 people × 720 windows × 8 shifts × 10 seeds), the six nearer [offsets](results/by_offset.csv) accounted for only 22 extra correct predictions, a gain of 0.013 points.

Against uniform ±16, adaptive ±16 gained 0.119 points under shifts and 0.247 on time on S07–S10. Across [ten folds](results/loso/scores.csv), it beat uniform ±8 for all ten people (+0.257 points on average). Against uniform ±16, four improved, five declined and one tied. The net loss was 3 out of 172,800 decisions (−0.0017 points).

At the narrower ±8 limit, adaptation helped more on time (+0.299 points) than under shifts (+0.018). The ten-fold changes were +0.421 and +0.056 respectively. All [paired differences](results/contrasts.csv) use unrounded scores.

## Does it matter which window gets which offset?

I saved the adaptive model’s choices and trained a second CNN with the same offsets reassigned to other windows. The first shuffle mixed offsets across each whole epoch, including the warm-up. That also changed the mix of offsets in each minibatch.

For a [second control](results/batch/scores.csv), added after the first comparison, I kept the three warm-up epochs identical and shuffled offsets only within each later minibatch. Adaptive ±16 gained 0.091 points over that replay under shifts. The difference was positive for nine of ten seeds and all four participants. Matching the offset to the window helped a little on this split. For shifted accuracy across participants, I would start with uniform ±16.

![Paired changes by training seed and participant](figures/controls.png)

## Reproduce the comparison

The [main instructions](../README.md#reproduce-the-results) cover both studies. To work on the adaptive study alone, run the commands below **from this directory**. The NumPy check reads the archived predictions, training records and epoch totals.

```shell
python audit.py --batch --details
python loso_replay.py --results results --verify-only
python matching.py --results results --verify-only
```

To reconstruct the archived minibatch order as well, use `python batch_control.py --results results --verify-only --device cuda`. PyTorch draws a different order on CPU.

To retrain separately, use a fresh output directory. This example reuses the original [width sweep](../results/sweep/scores.csv) for the ten-fold uniform baselines, as in the report.

```shell
python adaptive.py --download --data ../data --out rerun --device cuda --sweep ../results/sweep/scores.csv
python batch_control.py --results rerun --data ../data --device cuda
python loso_replay.py --results rerun --data ../data --device cuda
python audit.py --results rerun --batch --details
python matching.py --results rerun
python summarize.py --results rerun
python plot.py --results rerun --out rerun/figures
```

Omit `--download` to reuse cached MAT files. To refit the uniform baselines, drop `--sweep ../results/sweep/scores.csv`. For CPU training, use `--device cpu` in all training commands. When changing hardware, pass `--reference` to `audit.py` with a baseline from the same device or an empty directory to skip just the cross-study comparison. The archived figures use the `radius16` model selected in the original development run.

To recover the [four-window example](results/example.csv) in Table 1, run `python example.py --results results --data ../data --device cuda` in this directory on the reference setup. This optional check refits one adaptive model, matches its full draw history and reconstructs a four-window permutation cycle from the first adaptive epoch. It requires the archived CUDA random sequences.
