"""Parameter-free match reliability for mixing direct and aligned residuals."""
import torch
from torch import nn
import torch.nn.functional as F


class MRRM(nn.Module):
    """Score local correspondence reliability in each temporal direction."""

    def __init__(self, radius, *, aligned_only=False, agreement=True):
        super().__init__()
        self.aligned_only = aligned_only
        self.agreement = agreement
        axis = torch.arange(-radius, radius + 1, dtype=torch.float32)
        # Row-major (dy, dx), in the same order as LCMM._shifts.
        offsets = torch.cartesian_prod(axis, axis).T.contiguous()
        self.register_buffer("offsets", offsets[:, :, None, None], persistent=False)
        ring = torch.ones(3, 1, 3, 3)
        ring[:, :, 1, 1] = 0.
        self.register_buffer("ring", ring, persistent=False)

    def forward(self, q, mass, valid_count):
        if self.aligned_only:
            return torch.ones_like(mass)
        # q is conditional on a real match. The unmatched outlet does not
        # participate in this entropy. A single legal offset has zero entropy.
        entropy = -(q * q.clamp_min(1.e-12).log()).sum(1, keepdim=True)
        confidence = mass * (1. - entropy / valid_count.clamp_min(2.).log()).clamp(0., 1.)
        if not self.agreement:
            return confidence
        displacement = F.conv2d(q, self.offsets.float())

        # Weighted sums over neighbors only, with zero contribution from padding.
        fields = torch.cat((confidence, confidence * displacement), dim=1)
        sums = F.conv2d(fields, self.ring.float(), padding=1, groups=3)
        support = sums[:, :1]
        reference = sums[:, 1:] / support.clamp_min(1.e-6)
        error2 = (displacement - reference).square().sum(1, keepdim=True)
        # One feature-cell standard deviation. Fade out references with less
        # than one fully confident neighbor's worth of evidence.
        agreement = torch.exp(-.5 * error2) * support.clamp(max=1.)
        return confidence * agreement
