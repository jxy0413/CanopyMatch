"""Structure–appearance decomposition at a single encoder scale."""

import torch
from torch import nn
import torch.nn.functional as F


class SADM(nn.Module):
    """Use both cues for semantics and expose just the structural descriptor for matching.

    Call on the stacked dates so both use identical weights. There is no mixing
    between samples, temporal order dependence or requirement for canopy labels.
    """

    def __init__(self, in_channels, channels=64, *, energy=True, gradients=True):
        super().__init__()
        self.energy = energy
        self.gradients = gradients
        self.project = nn.Conv2d(in_channels, channels, 1, bias=False)
        self.appearance = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.SiLU(),
        )
        # Keep signed gradients and local texture in the same learned descriptor.
        self.texture = nn.Sequential(
            nn.Conv2d(3 * channels, channels, 1, bias=False),
            nn.SiLU(),
        )
        self.fuse = nn.Conv2d(2 * channels, in_channels, 1, bias=False)
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def _decompose(self, x):
        # Local contrast is evaluated in float32 even under mixed precision.
        # Exclude padding from both means so borders do not look like edges.
        z = x.float()
        low = F.avg_pool2d(z, 5, stride=1, padding=2, count_include_pad=False)
        high = z - low
        if not self.energy:
            return low.to(x.dtype), high.to(x.dtype)
        energy = F.avg_pool2d(high.square(), 5, stride=1, padding=2,
                              count_include_pad=False)
        # A contrast floor limits amplification of noise in flat areas.
        high = high * torch.rsqrt(energy + 1e-2)
        return low.to(x.dtype), high.to(x.dtype)

    def forward(self, f):
        low, high = self._decompose(self.project(f))
        appearance = self.appearance(low)
        if self.gradients:
            padded = F.pad(high, (1, 1, 1, 1), mode="replicate")
            dx = 0.5 * (padded[..., 1:-1, 2:] - padded[..., 1:-1, :-2])
            dy = 0.5 * (padded[..., 2:, 1:-1] - padded[..., :-2, 1:-1])
        else:
            # Keep the texture projection size and initialization unchanged.
            dx = dy = torch.zeros_like(high)
        structure = self.texture(torch.cat((high, dx, dy), dim=1))
        delta = self.fuse(torch.cat((appearance, structure), dim=1))
        enhanced = f + self.residual_scale * delta.to(f.dtype)
        return enhanced, structure
