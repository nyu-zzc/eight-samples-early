"""Offline tests on synthetic signals. No downloads, trained models or GPU needed."""
import hashlib
import json
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from scipy import signal
import torch

import run


class SSVEPChecks(unittest.TestCase):
    def test_offsets(self):
        self.assertEqual(run.SHIFTS, (0, -2, 2, -4, 4, -8, 8, -16, 16))
        self.assertEqual(run.TRAIN_SHIFTS, tuple(range(-8, 9)))
        self.assertEqual(run.ALL[:len(run.SHIFTS)], run.SHIFTS)
        self.assertEqual(len(set(run.ALL)), len(run.ALL))
        self.assertTrue(set(run.TRAIN_SHIFTS).issubset(run.ALL))
        self.assertTrue(all(0 <= 72 + s <= 1114 - 4 * 256 for s in run.ALL))

    def test_trial_order_and_shifted_fft(self):
        # Keep the complete data-to-features path, replacing only the file reads.
        raw = np.random.default_rng(5).standard_normal((12, 8, 1114, 15), dtype=np.float32)
        folder = MagicMock()
        folder.__truediv__.return_value.read_bytes.return_value = b""
        manifest = [{"name": "s5.mat", "sha": hashlib.sha1(b"blob 0\x00").hexdigest()}]
        with patch.object(run, "HERE") as here, patch.object(run.io, "loadmat", return_value={"eeg": raw}):
            here.__truediv__.return_value.read_text.return_value = json.dumps(manifest)
            bank, labels = run.features(folder, [5], "cpu", False, False)
        self.assertEqual(bank.shape, (9, 720, 8, 110))
        np.testing.assert_array_equal(labels.numpy(), np.repeat(np.arange(12), 60))
        sos = signal.butter(4, [6, 80], btype="bandpass", fs=256, output="sos")
        for target, trial, window in [(0, 0, 0), (7, 3, 2), (11, 14, 3)]:
            filtered = signal.sosfiltfilt(sos, raw[target, :, :, trial])
            idx = target * 60 + trial * 4 + window
            for j, offset in enumerate(run.SHIFTS):
                start = 72 + offset + window * 256
                z = np.fft.rfft(filtered[:, start:start + 256], n=874)[:, 10:120]
                z /= np.sqrt(np.mean(abs(z) ** 2))
                np.testing.assert_allclose(bank[j, idx].numpy(), z, atol=3e-6, rtol=3e-6)

    def test_matched_inputs(self):
        z = torch.full((2, 8, 110), 3 + 4j)
        model = run.network().eval()
        for name, planes in [("complex", [3, 4, 0]), ("magnitude", [0, 0, 5]), ("hybrid", [3, 4, 5])]:
            x = run.channels(z, name)
            expected = torch.tensor(planes, dtype=x.dtype).view(1, 3, 1, 1).expand(2, 3, 8, 110)
            torch.testing.assert_close(x, expected)
            torch.testing.assert_close(x, run.channels(z, name + "_aug"))
            self.assertEqual(model(x).shape, (2, 12))

    def test_measure_preserves_subject_and_offset(self):
        labels = torch.arange(12).repeat_interleave(60).repeat(2)
        bank = labels.to(torch.complex64).view(1, -1, 1, 1).repeat(9, 1, 1, 1)
        for j in range(9):
            bank[j, 720:720 + j] = 1  # Exactly j errors for the second person.
        def classifier(x):
            return torch.nn.functional.one_hot(x[:, 0, 0, 0].long(), 12)
        rows, preds = run.measure(classifier, bank, labels, [9, 7], "complex", 11)
        np.testing.assert_array_equal(preds, bank.real[:, :, 0, 0].numpy())
        self.assertEqual(len(rows), 18)
        for r in rows:
            misses = run.SHIFTS.index(r["offset"]) if r["subject"] == 7 else 0
            self.assertEqual((r["n"], r["correct"]), (720, 720 - misses))
            self.assertAlmostEqual(r["accuracy"], 1 - misses / 720)
            self.assertEqual(r["ms"], r["offset"] * 1000 / 256)

    def test_endpoint_means(self):
        rows = [dict(arm=arm, subject=s, seed=k, offset=d,
                     accuracy=i / 100 + (s - 7) / 10 + (k == 22) / 5 + abs(d) / 100)
                for i, arm in enumerate(run.ARMS) for s in [7, 8]
                for k in [11, 22] for d in run.SHIFTS]
        means = run.summarize(rows, [7, 8], [11, 22])
        shifts = {"aligned": 0, "shifted": 0.075, "extreme": 0.16}
        self.assertEqual(len(means), 3 * len(run.ARMS))
        for r in means:
            base = run.ARMS.index(r["arm"]) / 100 + shifts[r["endpoint"]]
            self.assertAlmostEqual(r["accuracy"], base + 0.15)
            self.assertAlmostEqual(r["subject_7"], base + 0.10)
            self.assertAlmostEqual(r["seed_22"], base + 0.25)


if __name__ == "__main__":
    unittest.main()
