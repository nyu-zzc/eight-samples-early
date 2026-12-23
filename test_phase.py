"""Synthetic CPU checks for phase sign, frequency grid, and the ablation controls."""
import unittest

import torch

import phase
import run


class PhaseTests(unittest.TestCase):
    def test_later_start_advances_phase(self):
        # A full-period tone is an exact sign/grid check for the idealized ramp.
        # The actual data use 256-sample crops zero-padded to 874 points.
        k = torch.tensor([10, 37, 119])
        t = torch.arange(874, dtype=torch.float64)
        ramps = phase.ramp("cpu")
        self.assertEqual(tuple(ramps.shape), (len(run.SHIFTS), 1, 1, 110))
        for j, d in enumerate(run.SHIFTS):
            shifted = torch.cos(2 * torch.pi * (t + d)[:, None] * k / 874)
            z = torch.fft.rfft(shifted, dim=0)[k, torch.arange(3)] / 437
            torch.testing.assert_close(ramps[j, 0, 0, k - 10], z.to(torch.complex64))

    def test_magnitude_and_relative_phase(self):
        rng = torch.Generator().manual_seed(14)
        z = torch.randn((6, 8, 110), dtype=torch.complex64, generator=rng)
        x = phase.scramble(z)
        again = phase.scramble(z)
        for mode in x:
            torch.testing.assert_close(x[mode], again[mode])
        for shifted in [*(z * phase.ramp("cpu")), *x.values()]:
            torch.testing.assert_close(shifted.abs(), z.abs())

        def cross(v):
            return v[:, 1:] * v[:, :1].conj()

        torch.testing.assert_close(cross(x["shared"]), cross(z))
        torch.testing.assert_close(x["shared"][:, 0], x["independent"][:, 0])
        self.assertFalse(torch.allclose(cross(x["independent"]), cross(z)))


if __name__ == "__main__":
    unittest.main()
