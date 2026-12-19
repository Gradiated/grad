import math
import unittest

import torch
from train import objective


class PreferenceTests(unittest.TestCase):
    def test_equal_odds_and_gradient_direction(self):
        ratios = torch.tensor([[0.7, 0.7]], requires_grad=True)
        loss = objective(None, None, ratios, beta=0.1).sum()
        self.assertAlmostEqual(loss.item(), math.log(2))
        loss.backward()
        torch.testing.assert_close(ratios.grad, torch.tensor([[-0.05, 0.05]]))

    def test_beta_scales_the_change_in_log_odds(self):
        ratios = torch.tensor([[2.0, -1.0], [-1.0, 2.0]])
        loss = objective(None, None, ratios, beta=0.5)
        self.assertAlmostEqual((loss[1] - loss[0]).item(), 1.5, places=5)
