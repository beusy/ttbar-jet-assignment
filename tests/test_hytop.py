"""Check the released HyTOP weights on random events. Skipped without PyTorch."""

from importlib.util import find_spec
from pathlib import Path
import unittest

import numpy as np

WEIGHTS = Path(__file__).resolve().parents[1] / "checkpoints/hytop/42/best.pt"


@unittest.skipUnless(find_spec("torch"), "PyTorch is not installed")
class HyTOPTests(unittest.TestCase):
    def setUp(self):
        import torch
        from toprec.hytop.model import load_model

        self.torch, self.model = torch, load_model(WEIGHTS).eval()
        rng = np.random.default_rng(0)
        x = rng.normal(size=(1, 9, 41)).astype("f4")      # seven jets, lepton, missing momentum
        x[..., 0] = rng.uniform(3, 5, (1, 9))
        x[..., 1] = rng.uniform(1, 3, (1, 9))
        x[:, 7:, 5:38] = np.nan
        x[..., 38:] = 0
        x[:, :7, 38] = x[:, 7, 39] = x[:, 8, 40] = 1
        self.x = torch.from_numpy(x)

    def scores(self, x):
        """Joint score of each shortlisted assignment of the first event."""
        with self.torch.inference_mode():
            out = self.model(x)
        jets = out["table"][out["shortlist"][0]].tolist()
        return {tuple(j): s for j, s in zip(jets, out["joint"][0].tolist()) if np.isfinite(s)}

    def assertSameScores(self, first, second):
        self.assertEqual(first.keys(), second.keys())
        for jets, score in first.items():
            self.assertAlmostEqual(score, second[jets], places=3)

    def test_jet_order(self):
        order = np.array([3, 0, 6, 2, 5, 1, 4])
        moved = self.scores(self.x[:, [*order, 7, 8]])
        back = {}
        for jets, score in moved.items():
            b, q1, q2, l = order[list(jets)].tolist()
            back[(b, min(q1, q2), max(q1, q2), l)] = score
        self.assertEqual(len(moved), 100)
        self.assertSameScores(self.scores(self.x), back)

    def test_empty_slots(self):
        padding = self.torch.full((1, 3, 41), self.torch.nan)
        padding[..., 38:] = 0
        padded = self.torch.cat((self.x[:, :7], padding, self.x[:, 7:]), 1)
        self.assertSameScores(self.scores(self.x), self.scores(padded))

    def test_training_loss(self):
        from toprec.hytop.train import total_loss

        truth = self.torch.tensor([[0, 1, 2, 3]])
        loss = total_loss(self.model(self.x), self.x, truth, self.torch.ones(4))
        loss.backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in self.model.parameters()))
