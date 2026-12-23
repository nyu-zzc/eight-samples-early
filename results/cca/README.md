# How clearly does the target stand out in the EEG?

S02 was a difficult case even after training with jitter. Under shifts, the CNN got 28.61% right when trained on the other nine people. A classifier that compares the EEG directly with reference waves scored 27.29%. The two methods usually did well on the same people, so I checked how much energy appeared at each target frequency compared with its neighbors.

## A baseline that needs no training

For each of the 12 targets, canonical correlation analysis (CCA) compares the eight EEG channels with six reference signals. These are sine and cosine waves at the target frequency and its second and third harmonics. The highest first canonical correlation wins. Starting a reference wave earlier or later keeps it within the same sine and cosine pair. Moving an EEG window also changes the samples at its edges.

On S07–S10, [CCA accuracy](summary.csv) was **74.48% on time, 73.87% across all eight shifts and 73.09% at ±16 samples**. I used the same offline filter, one-second crops and offset grid as the [CNN](../REPRODUCIBILITY.md#from-a-recording-to-a-prediction). Each [score](scores.csv) covers 720 windows. The split labels identify the original pilot groups.

The acquisition order in [Nakanishi et al. (2015)](https://doi.org/10.1371/journal.pone.0140703) matters when reading prediction arrays. Label 4 is 11.75 Hz and label 7 is 12.25 Hz.

| Label | Hz | Label | Hz | Label | Hz | Label | Hz |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 0 | 9.25 | 3 | 9.75 | 6 | 10.25 | 9 | 10.75 |
| 1 | 11.25 | 4 | 11.75 | 7 | 12.25 | 10 | 12.75 |
| 2 | 13.25 | 5 | 13.75 | 8 | 14.25 | 11 | 14.75 |

[cca.py](../../cca.py) centers the EEG and reference columns in float64 and uses a thin singular value decomposition to obtain an orthonormal basis for each. It discards singular values at or below the largest singular value times machine epsilon times the larger matrix dimension. The largest singular value of the cross-product of the two bases gives the first canonical correlation.

## Target power relative to nearby frequencies

I mean-centered each on-time window and zero-padded it to 1,024 samples. This samples the spectrum every 0.25 Hz while retaining the resolution of a one-second observation. For each participant, I averaged power at the labeled frequency and its next two harmonics over all 720 windows and eight channels. I repeated the calculation at ±1 and ±2 Hz around each harmonic. The contrast in decibels is `10 log₁₀(target power / nearby power)`. Only this retrospective calculation uses the true label to locate the peaks.

[S02 had the lowest contrast](quality.csv), just 0.054 dB. Across ten people, the [Spearman correlations](associations.csv) with contrast were 0.952 for shifted CCA accuracy and 0.879 for shifted CNN accuracy with uniform ±8 jitter. The correlation with the gain from jitter was −0.127. Contrast tracked how well the classifiers performed overall, with little relation to how much jitter helped.

## Reproduce

From the project root, put the ten MAT files in `data/`. This CPU run uses two BLAS threads and joins the archived leave-one-person-out results to the CCA scores.

```shell
python -m unittest -v test_cca
python cca.py --data data --loso results/loso/subjects.csv --out rerun/cca
```

Omit `--loso results/loso/subjects.csv` to compute the CCA and spectral measures alone.
