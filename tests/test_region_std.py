"""Readout and montage invariants. Local weights enable the end-to-end checks."""

import os
import unittest

import numpy as np
import torch

from denolem import DenoLEM, make_bipolar, resolve_montage
from denolem.readout import pool_tokens


class ReadoutTests(unittest.TestCase):
    def test_trial_axis_and_partial_window(self):
        # Two windows with zero within-window variance but a change between them.
        x = torch.tensor([[1., 1., 1., 1., 7., 7., 99., 99.],
                          [3., 3., 3., 3., 3., 3., 99., 99.]]).view(2, 2, 1, 4, 1)
        valid = x[..., 0] != 99
        y = pool_tokens(x, valid, torch.tensor([320, 160]), "region_std")
        expected = torch.tensor([[3., 8. ** .5], [3., 0.]])
        torch.testing.assert_close(y, expected)

    def test_population_sd_and_flatten_order(self):
        x = torch.tensor([[[[[1., 3.], [3., 9.]], [[0., 2.], [8., 6.]]]]])
        mask = torch.ones(x.shape[:-1], dtype=torch.bool)
        lens = torch.tensor([160])
        y = pool_tokens(x, mask, lens, "region_std")
        torch.testing.assert_close(y, torch.tensor([[2., 6., 4., 4., 1., 3., 4., 2.]]))
        torch.testing.assert_close(y[:, :4], pool_tokens(x, mask, lens, "region"))

    def test_absent_singleton_and_constant_tokens(self):
        x = torch.ones(1, 1, 3, 2, 1, requires_grad=True)
        mask = torch.tensor([[[[False, False], [True, False], [True, True]]]])
        y = pool_tokens(x, mask, torch.tensor([160]), "region_std")
        torch.testing.assert_close(y, torch.tensor([[0., 1., 1., 0., 0., 0.]]))
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad[~mask].abs().sum().item(), 0.)


class MontageTests(unittest.TestCase):
    def test_midpoint_and_membership(self):
        p, _, _ = resolve_montage(["Fpz", "Cz", "Pz", "Oz"])
        q, groups, valid = resolve_montage(["EEG Fpz-Cz", "Pz–Oz", "cz - fpz"])
        self.assertTrue(valid.all())
        torch.testing.assert_close(q[0], (p[0] + p[1]) / 2)
        torch.testing.assert_close(q[1], (p[2] + p[3]) / 2)
        torch.testing.assert_close(q[2], q[0])
        self.assertEqual(groups[:, 0].nonzero().flatten().tolist(), [4, 6])
        self.assertEqual(groups[:, 1].nonzero().flatten().tolist(), [16, 18])

    def test_aliases_and_reference_suffixes(self):
        for a, b in [("EEG F4-M1", "F4"), ("C3-A2", "C3"), ("O1-REF", "O1"),
                     ("F7-T3", "F7-T7"), ("T6-LE", "P8")]:
            coords, groups, _ = resolve_montage([a, b])
            torch.testing.assert_close(coords[0], coords[1])
            torch.testing.assert_close(groups[:, 0], groups[:, 1])

    def test_invalid_leads(self):
        with self.assertWarns(UserWarning):
            _, groups, keep = resolve_montage(["Cz", "T3-T7", "Cz-XYZ", "EOG", "C3-P3-P4"])
        self.assertEqual(keep.tolist(), [True, False, False, False, False])
        self.assertEqual(groups[:, 1:].sum().item(), 0)
        with self.assertRaises(ValueError):
            resolve_montage(["Cz-Cz", "not-an-electrode"])

    def test_subtraction_preserves_sign_and_batch(self):
        data = np.arange(48, dtype=np.float32).reshape(2, 3, 8)
        for x in (data, torch.from_numpy(data)):
            out, names = make_bipolar(x, ["EEG Fpz-REF", "Cz", "Pz"], [("Fpz", "Cz"), ("Cz", "Fpz")])
            np.testing.assert_array_equal(out[:, 0], x[:, 0] - x[:, 1])
            np.testing.assert_array_equal(out[:, 1], -out[:, 0])
            self.assertEqual(names, ["FPZ-CZ", "CZ-FPZ"])

    def test_invalid_pairs(self):
        for labels, pair in [(["T3", "T7"], ("T3", "T7")), (["Fpz", "Cz"], ("Cz", "Oz")),
                             (["Fpz-Cz", "Cz"], ("Fpz", "Cz")), (["C3", "C4"], ("C3", "C3"))]:
            with self.assertRaises(ValueError):
                make_bipolar(torch.zeros(2, 8), labels, [pair])


@unittest.skipUnless(os.getenv("DENOLEM_DIR"), "Set DENOLEM_DIR to a local model folder.")
class EncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DenoLEM.from_pretrained(os.environ["DENOLEM_DIR"], local_files_only=True)

    def test_default_and_compatibility(self):
        x = torch.randn(2, 4, 900, generator=torch.Generator().manual_seed(100))
        y, names = make_bipolar(x, ["Fpz", "Cz", "Pz", "Oz"], [("Fpz", "Cz"), ("Pz", "Oz")])
        f = self.model(y, names)
        self.assertEqual(tuple(f.shape), (2, 30720))
        torch.testing.assert_close(f[:, :15360], self.model(y, names, readout="region"))
        self.assertTrue((f[:, 15360:] >= 0).all())
        self.assertGreater(f[:, 15360:].max().item(), 0)
        self.assertEqual(tuple(self.model(y, names, readout="mean").shape), (2, 768))
        self.assertEqual(self.model(y[:, :, :100], names)[:, 15360:].abs().max().item(), 0)
        self.assertRaises(ValueError, self.model, y, names, readout="missing")

    def test_head_and_encoder_gradients(self):
        x = torch.randn(2, 200, generator=torch.Generator().manual_seed(17))
        labels = ["Fpz-Cz", "Pz-Oz"]
        head = torch.nn.Linear(30720, 2)
        head(self.model(x, labels)).sum().backward()
        self.assertTrue(torch.isfinite(head.weight.grad).all())
        weight = self.model.encoder.norm.weight
        weight.requires_grad_(True)
        try:
            self.model(x, labels)[:, 15360:].sum().backward()
            self.assertTrue(torch.isfinite(weight.grad).all())
            self.assertGreater(weight.grad.abs().sum().item(), 0.)
        finally:
            weight.grad = None
            weight.requires_grad_(False)
