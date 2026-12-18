"""Run with unittest discovery from the repository root."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from segment_mri_tumors import SPLITS, metrics
from synthetic_brain_mri import make_case, plan_training, sample_batch
from tumor_unet import TinyUNet, predict, segmentation_loss


class SegmentationTests(unittest.TestCase):
    def test_independent_cases(self):
        ids = [key for group in SPLITS.values() for key in group]
        self.assertEqual(len(ids), len(set(ids)))

    def test_empty_masks(self):
        zero = torch.zeros(3, 3, dtype=torch.bool)
        self.assertEqual(metrics(zero, zero)["dice"], 1)
        self.assertEqual(metrics(~zero, zero)["dice"], 0)

    def test_foreground_crops(self):
        cases = [make_case(201)]
        plan = plan_training(cases)
        plan["foreground_probability"] = 1.0
        image, mask = sample_batch(cases, plan, np.random.default_rng(1))
        self.assertTrue(mask.flatten(1).any(1).all())
        self.assertEqual(image.shape[2:], mask.shape[1:])

    def test_window_normalization(self):
        # Equal logits must give exactly one half even on the last row and column.
        image = torch.zeros(2, 79, 81)
        result = predict(torch.nn.Identity(), image, 48)
        torch.testing.assert_close(result, torch.full_like(result, 0.5))

    def test_empty_batch_gradients(self):
        model = TinyUNet()
        logits = model(torch.randn(2, 2, 32, 32))
        loss = segmentation_loss(logits, torch.zeros(2, 32, 32, dtype=torch.long), True)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
