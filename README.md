# Eight Samples Early

**Timing jitter in cross-subject SSVEP decoding**  
Zicheng Zhou · CS-GY 6953 · Project 3 · Individual project

[Read the report](report/Eight_Samples_Early.pdf) · [Explore the predictions](Explore.ipynb) · [Trace the numbers](results/REPRODUCIBILITY.md)

In [one trial](figures/01_signal.pdf), S09 watched a target flicker at 12.25 Hz. My CNN identified it correctly. When I started the one-second EEG window eight samples earlier, the CNN picked **11.75 Hz**. It made the same mistake with all three training seeds.

The windows share 248 of their 256 samples. Yet a 31.25 ms shift changes the starting phase of a 12.25 Hz wave by nearly 138°. Could the CNN still use phase to distinguish 12 targets if I varied the start time during training?

With up to eight samples of training jitter, the CNN picked 12.25 Hz on the early crop for all three seeds. Across four test participants, accuracy eight samples early rose from **80.73% to 88.33%**. On time, it went from 89.55% to 89.27%.

![Accuracy by start time and changes for each of the four participants](figures/02_holdout.png)

## Across all eight shifts

A gain of 4.97 percentage points in the [pilot](results/dev/summary.csv) on S05–S06 led me to pursue this question. I trained from scratch on S01–S06 and tested on S07–S10. Each model saw one crop per example per epoch. Uniform ±8 means I drew the offset from the integers −8 through +8 with equal probability.

| Input and test windows | No jitter | Uniform ±8 | Change (pp) |
|:--|--:|--:|--:|
| Complex spectrum, all shifts | 84.76% | 89.15% | **+4.38** |
| Complex spectrum, on time | 89.55% | 89.27% | −0.28 |
| Complex spectrum, ±16 samples only | 83.66% | 88.17% | +4.51 |
| Complex spectrum, middle two windows at all shifts | 88.68% | 92.88% | +4.21 |
| Magnitude only, all shifts | 79.52% | 79.82% | +0.31 |
| Complex spectrum plus magnitude, all shifts | 83.79% | 87.83% | +4.04 |

The complex input contains the real and imaginary parts of the spectrum. The [primary comparison](protocol.md) weights four participants, three seeds and eight shifts (±2, ±4, ±8, ±16 samples) equally. [Changes in percentage points](results/test/contrasts.csv) use unrounded scores. All analyses use the same offline EEG dataset.

S09 is worth a closer look in [the notebook](Explore.ipynb). Jitter helped by 4.39 points under shifts but cost 3.15 points on time. The other three participants improved on both measures. The [timing analysis](results/tolerance/README.md) lets you change the assumed timing error.

What about that 12.25 Hz trial? Across all of S09’s shifted windows at that frequency, the number of 11.75 Hz predictions actually rose from 323 to 336. [Figure 5](figures/05_errors.pdf) shows how much this error fell for the other three people.

## Follow-up experiments

- [Rotating phase while holding magnitude fixed](results/phase/README.md) gave a 4.09-point gain from jitter. With magnitude alone the gain was 0.31 points.
- In [leave-one-person-out testing](results/loso/subjects.csv), all ten people improved under shifts with uniform ±8, by 3.84 points on average. [Uniform ±4](results/sweep/summary.csv) gained 3.31 points under shifts and 0.24 on time.
- Letting the CNN [choose the range for each window](adaptive/README.md) gave 89.23% shifted accuracy on S07–S10 over ten seeds, compared with 89.06% for uniform ±8 and 89.11% for uniform ±16. Across ten folds, adaptive ±16 and uniform ±16 both averaged 79.77%. I would use the simpler uniform rule here.
- [Canonical correlation analysis (CCA)](results/cca/README.md) scored 73.87% under shifts on S07–S10. Across all ten people, both CCA and the CNN struggled most on S02, whose target frequencies stood out least from nearby frequencies.

## Reproduce the results

Run these commands from the project root in a fresh Python 3.12 environment. The reference machine used Windows, Python 3.12.10, PyTorch 2.7.1+cu128 and an RTX 5070 Ti. Skip the first line for a CPU installation.

```shell
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m unittest discover -v
python reproduce.py --all
python report/check.py
```

The last two commands check the archived experiments, the report tables and both windows from the opening trial without raw EEG or a GPU. Run `python reproduce.py` for the original study alone.

To train from the recordings and rebuild the figures, use an empty output directory.

```shell
python reproduce.py --all --train --download --out rerun --device cuda
```

This fetches about 154 MB from [12JFPM](https://github.com/mnakanishi/12JFPM_SSVEP) and verifies each file against [sources.json](sources.json). Use `--device cpu` for CPU training, or replace `--download` with `--data path/to/data` to reuse the ten MAT files. Add `--dry-run` to preview the steps. The [results guide](results/REPRODUCIBILITY.md), [figure sources](figures/README.md) and [report instructions](report/README.md) cover individual steps.

## Sources and assistance

[Nakanishi et al. (2015)](https://doi.org/10.1371/journal.pone.0140703) provided the recordings and the CCA reference. [Ravi et al. (2020)](https://doi.org/10.1088/1741-2552/ab6a67) motivated the comparison of complex and magnitude spectra. I adapted the preprocessing and CNN from their [public implementation](https://github.com/aaravindravi/Brain-computer-interfaces/blob/master/scripts/ssvep_utils.py), changing window placement, normalization, input planes, network layers and optimization. [Mai et al. (2023)](https://doi.org/10.1109/TNSRE.2023.3323351) studied phase-locked augmentation. In the main experiment I drew offsets independently of target class. [Bibliography](references.bib)

OpenAI Codex assisted with experiment design, implementation, running and checking experiments, figure preparation and writing.
