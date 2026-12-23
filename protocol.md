# SSVEP pilot protocol

How much accuracy does a one-second EEG classifier lose when a window starts early or late? Does varying the start during training reduce that loss?

## Participants and outcome

Use the EEG array from [Nakanishi et al. (2015)](https://doi.org/10.1371/journal.pone.0140703). Train the pilot on S01–S04 and use S05–S06 to decide whether to pursue this question. Reserve S07–S10. If the project goes ahead, train each model from scratch on S01–S06 and evaluate it once on S07–S10.

The primary comparison uses the real and imaginary parts of the spectrum. Train one CNN with fixed starts and a second with a fresh offset per example per epoch, drawn uniformly from the integers −8 through +8. Compare their 12-way classification accuracy across eight nonzero test offsets (±2, ±4, ±8 and ±16 samples). Average windows within each person, then give equal weight to each person, offset and training seed.

Report accuracy separately at zero offset and at ±16 samples. The first measures the cost or benefit when timing is exact. The second tests shifts beyond the training range.

## Matched training runs

- Filter each complete trial offline. Take four consecutive one-second windows beginning at sample 72, counting from zero. Add the test or training offset to the nominal start of each window and use the recorded samples without wrapping.
- Repeat both training conditions with magnitude alone and with all three inputs together. Keep the three input planes and the CNN architecture the same. Fill unused planes with zeros. The models have the same parameter count, although different first-layer weights receive a signal.
- Pair the runs by seed (11, 22 and 33) and minibatch order. Train for 20 epochs with one crop per example per epoch, batches of 128 and AdamW. Use a learning rate of 0.002 with cosine decay and weight decay of 0.01. Evaluate the final epoch.
