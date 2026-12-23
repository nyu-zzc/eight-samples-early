# Adaptive Time-Shift Augmentation for Cross-Subject SSVEP Decoding

[Read the PDF](Eight_Samples_Early.pdf) or [edit the text and tables](paper.md). Each main heading in the Markdown starts a new page. The PDF builder replaces each PNG with the vector version beside it. The [figure notes](../figures/README.md) give the source of each panel.

## Check the numbers

From the project root, run the following with NumPy installed.

```shell
python report/check.py
```

This checks the real four-window shuffle in Table 1 and calculates the percentages and differences in Tables 2–4 directly from the per-run scores. It also checks the two windows in S09’s fifth trial and the counts of 12.25 Hz predictions that landed on 11.75 Hz. The [training example](../adaptive/results/example.csv) records the five probes, argmax and actual assignments in one permutation cycle. The [adaptive notes](../adaptive/README.md) explain how to reconstruct it.

## Build the report

```shell
python -m pip install -r report/requirements.txt
python report/build.py
```

The first page links to the [project repository](https://github.com/nyu-zzc/eight-samples-early). The builder takes the address from [paper.md](paper.md). Use the `--repo` option to override it for a fork.

The builder uses Cambria for the text, Georgia for headings and Calibri for tables and captions. It finds them in the Windows Fonts directory. On a different platform, pass a licensed font directory using the `--fonts` option. The PDF embeds font subsets. For table widths and spacing, see [build.py](build.py).
