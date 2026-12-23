# Figure sources

## Find the opening example

The [first figure](01_signal.pdf) shows the fourth one-second window from S09’s fifth stored trial at 12.25 Hz. It normally starts at sample 840. Start it at 832 instead and the two windows share samples 840 through 1087. The [display trace](../results/signal/case.csv) averages the eight electrodes and scales by the root mean square over all 264 samples. The CNN receives the eight channels separately.

You can look up this example in the saved [predictions](../results/test/predictions.npz) with NumPy. Run the following from the project root. S09 is the third test participant and 12.25 Hz has [acquisition label 7](../results/cca/README.md).

```python
import json
from pathlib import Path

import numpy as np

test = Path("results/test")
meta = json.loads((test / "metadata.json").read_text())
i = 2 * 720 + 7 * 60 + 4 * 4 + 3  # participant, target, trial, window
with np.load(test / "predictions.npz") as pred:
    print("Target", pred["truth"][i])
    for offset in (0, -8):
        row = meta["offsets"].index(offset)
        for model in ("complex", "complex_aug"):
            labels = [int(pred[f"{model}_{s}"][row, i]) for s in meta["seeds"]]
            print(offset, model, labels)
```

Both models predict 7 on time. Eight samples early, `complex` predicts 4 (11.75 Hz) and `complex_aug` predicts 7 (12.25 Hz) under each seed. The [spectra beside the example](../results/signal/spectra.csv) average normalized magnitudes for those targets over S01–S06, the training participants.

## Read the other panels

| Figure | What the comparison uses | Source data |
|:--|:--|:--|
| [2. Test participants](02_holdout.pdf) | Signed offsets and paired changes for S07–S10, averaged over seeds 11, 22 and 33 for the CNNs | [CNN scores](../results/test/scores.csv), [changes](../results/test/contrasts.csv), [CCA scores](../results/cca/scores.csv) |
| [3. Jitter range](03_width.pdf) | Changes from no jitter. Bars span one sample standard deviation on each side of the mean across ten people. The heatmap shows each person’s gain under shifts for four jitter ranges. | [Range sweep](../results/sweep/summary.csv) |
| [4. Matching shifts to windows](../adaptive/figures/matching.pdf) | Three controlled contrasts on S07–S10 and five within-batch replays per fold and training seed. Each point in panel b averages three seeds. | [Paired contrasts](../adaptive/results/matching.csv), [folds](../adaptive/results/loso/scores.csv), [replays](../adaptive/results/loso_replay/scores.csv) |
| [5. Phase](04_phase.pdf) | Real crops, phase ramps and two ways of randomizing phase, with one fixed random draw across models | [Crop and ramp scores](../results/phase/scores.csv), [random angles](../results/phase/scramble.csv), [summary](../results/phase/summary.csv) |
| [6. Errors](05_errors.pdf) | Ten people for spectral contrast and four for the uniform ±8 confusion matrix. Each row uses all 5,760 shifted decisions for one true target, including correct predictions in the denominator. | [Contrast](../results/cca/quality.csv), [target errors](../results/test/failures.csv), [predictions](../results/test/predictions.npz), [metadata](../results/test/metadata.json) |
| [7. Timing error](06_tolerance.pdf) | Thirty-three measured start times and nine assumed error distributions | [Scores](../results/tolerance/scores.csv), [probabilities](../results/tolerance/weights.csv), [weighted means](../results/tolerance/summary.csv) |

## Redraw the figures

From the project root, use the archived data to generate PDF, SVG and PNG files in a separate directory. SVG text stays editable.

```shell
python figures.py --out redraw
python adaptive/plot.py --results adaptive/results --out redraw/adaptive
```

Add `--tiff tiff` to either command for optional 600 dpi copies. To rebuild the source tables for Figure 1 from the recordings, run `python signals.py --data data --out rerun/signal` with the S01–S06 and S09 MAT files in `data/`. See the [report instructions](../report/README.md) for placing the vector figures in the PDF.
