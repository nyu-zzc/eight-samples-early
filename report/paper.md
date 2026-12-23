# Eight Samples Early

*Timing jitter in cross-subject SSVEP decoding*

Zicheng Zhou (zz11018) · Individual project · December 2026

Code and results · [https://github.com/nyu-zzc/eight-samples-early](https://github.com/nyu-zzc/eight-samples-early)

**Abstract.** Starting a one-second EEG window 31 ms early cost a convolutional neural network (CNN) 8.82 percentage points of accuracy. Could the CNN still use phase to identify a flickering target if the timing varied during training? On four held-out participants, drawing one offset per window within ±8 samples raised mean accuracy across eight shifts from 84.76% to 89.15%. At the original start, accuracy fell from 89.55% to 89.27%. Changing phase alone reproduced most of the gain. I then let the CNN set the range per window. Across ten leave-one-person-out folds, adaptive and uniform jitter with the same ±16 cap both scored 79.77%.

## Two answers for the same flicker

S09 watched a target flicker at 12.25 Hz. The CNN identified it correctly from the fourth one-second window. I started that window eight samples earlier and ran the CNN again. It picked 11.75 Hz. All three training seeds gave the same pair of answers.

![Figure 1. Window placement and neighboring targets.](../figures/01_signal.png)

**Figure 1.** **a** The windows share 248 of 256 samples (S09, 12.25 Hz, trial 5, window 4). Shading marks the samples unique to each crop. For display, I scaled the eight-channel mean by its root mean square over all 264 samples. **b** Mean normalized spectra across channels, windows and trials of S01–S06. Dotted lines mark the targets.

A flickering target can evoke a periodic EEG response called a steady-state visual evoked potential (SSVEP). In these recordings [1], adjacent targets are 0.5 Hz apart. Their peaks overlap in a one-second spectrum, so phase can help tell them apart. But at 256 samples per second, an eight-sample shift moves the starting phase of a 12.25 Hz sinusoid by nearly 138°.

Training with jitter fixed the early prediction for all three seeds. But in the second window of the same trial, the CNN now chose 12.75 Hz even when the start was exact. How often did jitter fix an error, and how often did it create one?

# Training on slightly different windows

## The comparison

Ravi et al. [2] trained CNNs to identify a flickering target for someone whose EEG the model had never seen. With one-second windows on the twelve-target dataset, they reported 81.6% accuracy using complex Fourier coefficients and 70.5% using magnitude alone. I wanted to know how much of that 11.1-point margin depends on getting the start time right.

Mai et al. [3] used phase-locked shifts to augment limited calibration data. Here a timing error can occur at any target frequency. I drew each training offset from the same distribution for every class, then tested both early and late starts.

## Participants and windows

The 12JFPM dataset [1] has ten participants, eight electrodes and 15 trials per target. In a pilot on S05–S06, jitter raised accuracy on shifted windows from 66.56% to 71.53%. I chose this project after the pilot and fixed the shifts, seeds and comparison before testing on S07–S10.

### Table 1. Which recordings each model saw

| Experiment | Training | Evaluation | CNN fits |
|:--|--:|--:|--:|
| Pilot | S01–S04 | S05–S06 | 18 |
| Primary comparison | S01–S06 | S07–S10 | 18 |
| Leave one person out | Other nine | Each of ten | 90 |
| Three additional jitter ranges | Other nine | Each of ten | 90 |

> The first two rows each cover three inputs, two training rules and three seeds. The last two reuse the same ten participants. Later phase and adaptive experiments use separate fits.

I filtered each 1,114-sample trial forward and backward with a fourth-order Butterworth bandpass (6–80 Hz). This offline filter uses the full trial. Starting at samples 72, 328, 584 and 840, counting from zero, I took four 256-sample windows. **No jitter** keeps these starts. **Uniform ±8** adds a fresh integer from −8 through +8 to each start every epoch. Each model sees one crop per window per epoch.

## A common CNN for three inputs

I zero-padded each window to 874 samples, kept FFT bins 10–119 and divided by the root mean square magnitude across channels and retained bins. The CNN received real and imaginary parts, magnitude, or all three. Unused input planes were zero.

The first convolution mixes electrodes (8 × 1) and the second spans neighboring bins (1 × 7). Each uses 16 filters, batch normalization and ReLU. Dropout rates are 0.20 and 0.45. A linear layer returns twelve logits. Each CNN has 22,220 parameters, with fewer active weights when an input plane is zero.

I paired initialization and batch order across runs for seeds 11, 22 and 33. Training used cross-entropy, AdamW, batches of 128, weight decay 0.01 and a cosine schedule starting at 0.002. I evaluated the final model after 20 epochs.

# The cost of starting early

Eight samples early, the complex CNN fell from 89.55% to 80.73%. Eight samples late, it scored 83.77%. Training with uniform ±8 jitter narrowed that gap. Accuracy reached 88.33% on the early windows and 89.85% on the late ones.

![Figure 2. Accuracy at each start time and individual gains.](../figures/02_holdout.png)

**Figure 2.** Results for S07–S10. **a** Each point averages 720 windows per person and, for the CNNs, three seeds. Shading marks the jitter range used in training. **b** Each line joins one person’s on-time and shifted changes for the complex CNN. Changes are uniform ±8 minus no jitter, in percentage points (pp).

### Table 2. Accuracy on the four test participants (%)

| Input | On time, none | On time, ±8 | Shifted, none | Shifted, ±8 | Gain (pp) |
|:--|--:|--:|--:|--:|--:|
| Magnitude | 79.93 | 80.32 | 79.52 | 79.82 | +0.31 |
| Complex | 89.55 | 89.27 | 84.76 | 89.15 | +4.38 |
| Both | 88.52 | 88.55 | 83.79 | 87.83 | +4.04 |
| CCA | 74.48 | — | 73.87 | — | — |

> “None” and “±8” refer to training jitter. Shifted accuracy gives equal weight to ±2, ±4, ±8 and ±16 samples, participants and seeds. Gains use unrounded shifted scores.

Without jitter, the advantage of complex features over magnitude shrank from 9.62 points on time to 5.25 under shifts. With jitter it grew back to 9.33. Adding magnitude to the complex input brought little benefit. Canonical correlation analysis (CCA) [1] compares EEG with sine and cosine templates at each target and its next two harmonics. Its accuracy changed little with timing.

## Counting the decisions that changed

Across 69,120 paired predictions, jitter corrected 4,573 mistakes and introduced 1,543. That leaves 3,030 more correct decisions, a gain of 4.38 points. The gains for the three seeds were 4.08, 4.51 and 4.55 points. The sample SD across the four people was 1.74 points. Leaving one person out of the average gave gains from 3.85 to 5.19.

# Diminishing returns from wider jitter

I held out each participant in turn and trained on the other nine. Without jitter, on-time accuracy was 80.56% for the complex CNN and 69.51% for magnitude alone. That 11.05-point gap was close to the 11.1 points Ravi et al. [2] reported.

![Figure 3. Accuracy by training range for all ten participants.](../figures/03_width.png)

**Figure 3.** Changes from no jitter in ten folds. **a** Mean ± one sample SD across people after averaging three seeds. **b** Each cell gives one person’s gain across the same eight shifted test positions.

### Table 3. Accuracy by training range in the ten folds

| Training range | On time (%) | Shifted (%) | At ±16 (%) | Shifted gain (pp) |
|:--|--:|--:|--:|--:|
| No jitter | 80.56 | 75.67 | 74.28 | — |
| Uniform ±2 | 80.86 | 77.73 | 76.27 | +2.07 |
| Uniform ±4 | 80.80 | 78.98 | 77.57 | +3.31 |
| Uniform ±8 | 79.81 | 79.51 | 78.31 | +3.84 |
| Uniform ±16 | 79.81 | 79.77 | 79.37 | +4.10 |

Every participant gained on shifted windows at every range I tried. Uniform ±2 gave half the gain of uniform ±16. Moving from ±4 to ±8 added another 0.53 points under shifts, at a cost of 0.98 points on time. With a reliable trigger I would start with ±4.

Doubling the range from ±8 to ±16 helped most at the two extremes, adding 1.05 points there. At zero offset the two models were within 0.01 points of each other.

## A check on the window edges

At +16 the last window ends two samples before the recording stops. Could the edges explain the gain? When I kept only the middle two windows on S07–S10, uniform ±8 still raised shifted accuracy from 88.68% to 92.88%, a gain of 4.21 points.

# Separating phase from the window edges

When I moved S09’s window, I changed two things at once. A different part of the oscillation landed at the start, and eight new samples replaced eight old ones. Even a classifier that sees only magnitude can respond to that second change. I tested how closely a change in phase alone could mimic the real shift.

## Rotate the spectrum and keep its magnitude

For each electrode c and frequency bin k, I started with the complex coefficient from the original window. To mimic an offset of d samples I applied a phase ramp across the bins.

$$Z(c, k, d) = Z(c, k, 0) × exp(2πi k d / 874)$$

The denominator is the FFT length. At each frequency, all electrodes rotate through the same angle, preserving both magnitude and the phase differences between electrodes. I refit the six complex CNNs to recover their weights. On real windows they matched all 155,520 archived predictions.

![Figure 4. Two phase interventions.](../figures/04_phase.png)

**Figure 4.** Phase tests on S07–S10, averaged over three seeds. **a** The gain from uniform ±8 jitter on real windows and on phase ramps applied to the original spectrum. Shading marks the training range. **b** On-time accuracy with intact phase, a random angle shared across electrodes or a separate angle for each electrode. The models use the same random draws.

The gain peaked eight samples early in both tests. Across the eight nonzero shifts, jitter raised accuracy on the rotated inputs from 85.33% to 89.41%. The gain of 4.09 points was close to the 4.38 on real crops. Even the individual predictions agreed 94.78% of the time without jitter and 95.95% with jitter. Phase alone can reproduce much of the timing effect.

## Break the relationship between electrodes

I drew a random angle at each frequency in each window. When all eight electrodes shared that angle, the jitter-trained CNN still scored 88.25%. Giving each electrode its own angle dropped accuracy to 57.38%. The CNN appears to use the relative phase between channels, which survives a common shift.

# One pair of targets, two error rates

Did the improvement in Figure 1 hold up across S09’s other windows? I counted all 1,440 shifted decisions for the 12.25 Hz target. Without jitter the CNN chose 11.75 Hz 323 times. With jitter it made that mistake 336 times. S09 was the only participant in the test group for whom this error became more frequent.

![Figure 5. Variation across participants and targets.](../figures/05_errors.png)

**Figure 5.** **a** CCA and leave-one-person-out CNN accuracy under shifts. Contrast uses 720 on-time windows per person. **b** One directional error on S07–S10 across 15 trials, four windows, eight shifts and three seeds per person. **c** Errors with uniform ±8 as a percentage of all 5,760 decisions per true target. Gray cells hide correct predictions.

Pooled over S07–S10, that error rate fell from 14.91% to 12.22%. It was still the most common mix-up, nearly twice as frequent as the reverse error (6.98%). All twelve targets gained under shifts, led by 13.25 Hz (+8.68 points).

## Similar gains, very different starting points

In the ten folds, S02 gained 1.61 points and S08 gained 1.34. After jitter training their accuracies were 28.61% and 97.36%. CCA struggled with S02 too. How clearly did the flicker stand out in the EEG?

I compared power at the labeled frequency and its next two harmonics with power 1 and 2 Hz on either side of each peak. Contrast is ten times the base-10 log of the ratio of pooled means. S02 had the lowest contrast (0.05 dB) and S08 the highest (8.70 dB).

Across ten people, this label-based measure tracked shifted accuracy for CCA (Spearman ρ = 0.95) and the CNN (ρ = 0.88), but told me little about the gain from jitter (ρ = −0.13).

# Letting the CNN choose the range

Should the next update use the hardest crop, or draw one nearby? After three epochs of uniform jitter, I scored five starts per window before each epoch. For a cap of 16, I drew one distance from 1–8 and one from 9–16, then tested both signs and zero.

Suppose the five starts are 0, ±3 and ±12. If +3 has the highest loss, I draw from −8 to +8. If zero is hardest, I keep it. Either outer probe gives ±16. All draws are uniform and 25% use the full range regardless of loss. On S05–S06 this beat using the hardest crop directly at both caps (8 and 16). The best adaptive score was 72.14% at ±16.

![Figure 6. Controlling for the maximum training offset.](../adaptive/figures/adaptive.png)

**Figure 6.** **a** Changes from uniform ±8 on S07–S10 over ten paired seeds. Shading marks the two largest offsets. **b** Adaptive minus uniform jitter at a cap of 16, averaged over eight shifts and three seeds per held-out person. S08 tied.

### Table 4. Follow-up accuracy on S07–S10 across ten paired seeds (%)

| Training rule | On time | ±2, ±4, ±8 | ±16 only | All shifts | Gain (pp) |
|:--|--:|--:|--:|--:|--:|
| Uniform ±8 | 89.60 | 89.41 | 88.02 | 89.06 | — |
| Adaptive ±8 | 89.90 | 89.44 | 88.00 | 89.08 | +0.02 |
| Uniform ±16 | 89.26 | 89.27 | 88.63 | 89.11 | +0.05 |
| Adaptive ±16 | 89.51 | 89.42 | 88.64 | 89.23 | +0.17 |
| Within-batch shuffle | 89.49 | 89.33 | 88.55 | 89.14 | +0.07 |

> Gains compare all eight shifts with uniform ±8. This follow-up extends the original three seeds to ten (11, 22, …, 110).

Adaptive ±16 gained 382 correct decisions over uniform ±8, including 360 at ±16. Against uniform ±16 the adaptive gain was 0.12 points. After identical warm-up, shuffling the chosen offsets within each minibatch cost 0.09 points. Matching offsets to windows helped a little on these four people.

Both ±16 rules scored 79.77% across ten folds. Uniform jitter won by three decisions out of 172,800 and trained faster on S01–S06 (median 1.05 vs 1.24 s per fit). I would use it here.

# Choosing a range for a recording session

In the second window of the opening trial, the target still flickered at 12.25 Hz, but the model trained with jitter picked 12.75 Hz. Across 2,160 on-time decisions for S09, uniform ±8 corrected 48 errors and introduced 116. That cost 3.15 points, even though the same model gained 4.39 on shifted windows.

![Figure 7. Measured accuracy and a timing sensitivity analysis.](../figures/06_tolerance.png)

**Figure 7.** **a** Measured accuracy on S07–S10 at every integer offset from −16 to +16, averaged over three seeds. Shading marks the ±8 training range. **b** I weighted these measurements by a hypothetical zero-mean Gaussian timing error, rounded to the nearest sample and clipped at ±16. The horizontal axis gives its SD before clipping.

At a timing SD of 2 ms, the mean effect of jitter was −0.05 points. At 16 ms it was +3.13. At 8 ms the group had already gained 1.31 points while S09 still lost 0.67. The 4.38-point gain in Table 2 gives a 62.5 ms error as much weight as a 7.8 ms error. With a precise trigger, that overstates the benefit.

For a new recording session I would first log the actual delay between the stimulus and the EEG trigger. That distribution would let me pick a training range on development participants, then test it with a causal filter on new users. In these ten recordings, a simple uniform draw already recovered most of the accuracy lost to timing.

## Contribution and sources

> I chose the SSVEP timing question and the adaptive comparison for this individual project. OpenAI Codex assisted with design, code, training, checks, figures and writing. I used the [12JFPM recordings](https://github.com/mnakanishi/12JFPM_SSVEP) [1] and adapted the [preprocessing and CNN](https://github.com/aaravindravi/Brain-computer-interfaces/blob/master/scripts/ssvep_utils.py) from [2], changing the windows, scaling, input planes, layers and optimizer.

## References

[1] M. Nakanishi, Y. Wang, Y.-T. Wang and T.-P. Jung. A comparison study of canonical correlation analysis based methods for detecting steady-state visual evoked potentials. **PLOS ONE** 10, e0140703 (2015). [doi:10.1371/journal.pone.0140703](https://doi.org/10.1371/journal.pone.0140703)

[2] A. Ravi, N. Heydari Beni, J. Manuel and N. Jiang. Comparing user-dependent and user-independent training of CNN for SSVEP BCI. **J. Neural Eng.** 17, 026028 (2020). [doi:10.1088/1741-2552/ab6a67](https://doi.org/10.1088/1741-2552/ab6a67)

[3] X. Mai, J. Ai, Y. Wei, X. Zhu and J. Meng. Phase-locked time-shift data augmentation method for SSVEP brain-computer interfaces. **IEEE Trans. Neural Syst. Rehabil. Eng.** 31, 4096–4105 (2023). [doi:10.1109/TNSRE.2023.3323351](https://doi.org/10.1109/TNSRE.2023.3323351)
