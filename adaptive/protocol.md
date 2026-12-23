# Adaptive timing study

This follow-up uses the ten participants from the [original study](../protocol.md). The main question is how much a rule that adapts to each training window gains over uniform ±8 jitter. Uniform ±16 provides a comparison at the same maximum offset as the wider adaptive rule.

## Choose the rule on development data

Train on S01–S04 and choose on S05–S06 with seeds 11, 22 and 33. Test two rules, `radius` and `target`, at limits of 8 and 16 samples. Within each limit, retain the rule with higher shifted accuracy, favoring `radius` in a tie. Of those two winners, designate the one with higher development accuracy as the primary candidate, favoring 8 in a tie. Carry both forward even if a uniform rule scores higher.

## Choose a crop during training

Use the original complex CNN, preprocessing and 20-epoch schedule. Match initialization, minibatch order, dropout stream, learning rate and gradient updates across runs. The uniform baselines draw one integer offset per window per epoch with limits of 4, 8 or 16.

1. For epochs 1–3, draw uniformly over the full range from −R to +R for the chosen limit R.
2. Before each of epochs 4–20, draw one integer distance from 1 through R/2 and one from R/2 + 1 through R for each training window. Evaluate the current network at zero and both signs of each draw. Turn off dropout and freeze batch normalization statistics.
3. Find the start with the highest cross-entropy loss for the training label. For `radius`, use zero if the nominal crop was hardest. If the nearer pair contained the hardest crop, draw uniformly within ±R/2. Otherwise draw uniformly within ±R. For `target`, use the hardest signed offset itself.
4. With probability 0.25, use a uniform full-range draw instead. Resume training with one crop per example. At test time, classify the supplied crop in a single pass.

For the shuffle control, record the primary candidate’s offsets and permute them across training windows within each epoch. Train a separate copy of the CNN from the same seed using those recorded offsets. This keeps each epoch’s offset counts fixed while changing which windows receive them.

## Compare the models

Train on S01–S06 and evaluate on S07–S10 using ten paired seeds (11, 22, …, 110). Report the original three seeds separately as well. For a sensitivity check, hold out each of the ten participants in turn and train on the other nine using seeds 11, 22 and 33.

The primary outcome is the change from uniform ±8 in mean accuracy over ±2, ±4, ±8 and ±16 samples, with equal weight for each offset, participant and seed. Also report performance on time and at ±16, changes by participant and seed, training cost, and comparisons with the uniform rule at the same limit and the shuffled control.
