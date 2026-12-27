"""CPU model checks and optional full-network CUDA smoke test."""
import os
import unittest

import torch

from models import CanopyMatch, LCMM, MRRM, SADM, objective, predict
from models.canopymatch import MatchingStage


class MatchingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_transport_capacity_and_symmetry(self):
        matcher = LCMM(channels=8, radius=2).eval()
        a, b = torch.randn(2, 2, 8, 5, 7)
        descriptors = (torch.nn.functional.normalize(x, dim=1) for x in (a, b))
        _, logits = matcher._scores(*descriptors)
        self.assertEqual(int(logits[0, :, 0, 0].isfinite().sum()), 9)
        plan, unmatched = matcher._solve(logits)
        self.assertTrue((plan >= 0).all())
        self.assertLessEqual(plan.sum(1).max().item(), 1.000001)
        torch.testing.assert_close(plan.sum(1, keepdim=True) + unmatched,
                                   torch.ones_like(unmatched))
        forward, reverse = plan.chunk(2)
        torch.testing.assert_close(matcher._reverse(forward), reverse)
        evidence, u1, u2 = matcher(a, b)
        torch.testing.assert_close(matcher(b, a), (evidence, u2, u1))

    def test_shared_capacity(self):
        # Two aligned source hypotheses compete for one surviving target.
        scores = torch.full((1, 9, 3, 4), -30.)
        scores[0, 4, 1, 1] = scores[0, 3, 1, 2] = 15.
        for independent in (True, False):
            m = LCMM(radius=1, independent=independent)
            _, valid = m._scores(torch.ones(1, 1, 3, 4), torch.ones(1, 1, 3, 4))
            plan, _ = m._solve(scores.masked_fill(~valid.isfinite(), -torch.inf))
            assigned = m._reverse(plan[:1]).sum(1)[0, 1, 1].item()
            if independent:
                self.assertGreater(assigned, 1.99)
            else:
                self.assertLessEqual(assigned, 1.000001)

    def test_reliability(self):
        gate = MRRM(radius=1)
        self.assertEqual(sum(p.numel() for p in gate.parameters()), 0)
        q = torch.zeros(1, 9, 3, 3)
        q[:, 4] = 1
        mass = torch.ones_like(q[:, :1])
        counts = torch.full_like(mass, 9)
        torch.testing.assert_close(gate(q, mass, counts), mass)
        torch.testing.assert_close(gate(torch.full_like(q, 1 / 9), mass, counts), 0 * mass)
        mass.zero_()
        mass[..., 1, 1] = 1
        torch.testing.assert_close(gate(q, mass, counts), 0 * mass)

    def test_stage_backward(self):
        stage = MatchingStage(SADM(16, 8), 32, 1, 5, "abc", active=True)
        inputs = torch.randn(2, 2, 16, 5, 7, requires_grad=True)
        (a, b), delta, (u1, u2) = stage(*inputs)
        self.assertEqual(delta.shape, (2, 32, 5, 7))
        self.assertEqual(u1.shape, u2.shape)
        ((a - b).square().mean() + delta.square().mean()).backward()
        for name, parameter in stage.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)


class ReadoutTests(unittest.TestCase):
    def test_direction_and_destination(self):
        for n in (3, 5):
            target = torch.arange(n).view(1, 1, n)
            nc = 3 if n == 3 else 4
            a = torch.zeros(1, nc, 1, n)
            b = torch.zeros_like(a)
            cd = torch.zeros(1, 2, 1, n)
            cd[:, 1, :, 1:] = 1
            a[:, -1, :, 1:-1] = 10
            b[:, -1, :, -1] = 10
            for loss in range(1, n - 1):
                b[:, loss if n == 3 else loss - 1, :, loss] = 10
            torch.testing.assert_close(predict((cd, a, b), n), target)

    def test_ignored_pixels_and_gradients(self):
        for n in (3, 5):
            nc = 3 if n == 3 else 4
            logits = tuple(torch.randn(2, c, 4, 5, requires_grad=True) for c in (2, nc, nc))
            y = torch.randint(n, (2, 4, 5))
            y[:, 0] = 255
            y[:, 1] = 254 if n == 5 else 255
            self.assertEqual(objective(logits, torch.full_like(y, 255), n).item(), 0.)
            self.assertTrue(objective(logits, torch.zeros_like(y), n).isfinite())
            objective(logits, y, n).backward()
            for x in logits:
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertEqual(x.grad[:, :, :2].count_nonzero().item(), 0)


@unittest.skipUnless(os.environ.get("CANOPYMATCH_TEST_CUDA") == "1",
                     "Set CANOPYMATCH_TEST_CUDA=1 on a configured GPU host")
class CudaTests(unittest.TestCase):
    def test_full_model(self):
        for n, expected in ((5, 58_625_680), (3, 58_625_551)):
            net = CanopyMatch(num_classes=n).cuda().train()
            self.assertEqual(sum(p.numel() for p in net.parameters()), expected)
            images = torch.randn(2, 2, 3, 64, 64, device="cuda")
            outputs, maps = net(*images, return_maps=True)
            self.assertEqual(set(maps), {2, 3})
            y = torch.randint(n, (2, 64, 64), device="cuda")
            self.assertEqual(predict(outputs, n).shape, y.shape)
            objective(outputs, y, n).backward()
            for p in net.scales.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())


if __name__ == "__main__":
    unittest.main()
