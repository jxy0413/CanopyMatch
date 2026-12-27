"""Local competitive matching on a sparse grid of directed displacement edges."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from .mrrm import MRRM


class LCMM(nn.Module):
    """Return symmetric change features and two *ordered* unmatched maps.

    Each endpoint has unit capacity and an independent unmatched outlet.
    A source and a target use the same affinity and share the same edge mass.
    All normalizations are over real image positions, including at tile edges.
    """

    def __init__(self, channels=64, radius=2, iterations=5, *, reliable=True,
                 independent=False, smoothing=True, aligned_only=False, agreement=True):
        super().__init__()
        if radius < 0 or iterations < 1:
            raise ValueError("Expected radius >= 0 and at least one Sinkhorn step")
        self.radius, self.iterations = radius, iterations
        self.width = 2 * radius + 1
        self.independent = independent
        self.use_smoothing = smoothing
        if smoothing:
            self.smoothing = nn.Parameter(torch.tensor(-1.0))
        else:
            self.register_buffer('smoothing', torch.tensor(-1.0))
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        # Each direction has its own slack mass. Sharing its cost preserves
        # time reversal symmetry of the matching operation.
        self.dustbin = nn.Parameter(torch.tensor(0.0))
        self.readout = nn.Sequential(
            nn.Conv2d(channels + 3, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
        )

        self.mrrm = (MRRM(radius, aligned_only=aligned_only, agreement=agreement)
                     if reliable else None)

    def _shifts(self, x, padding=0.):
        # Views of a single padded tensor avoid a B x C x K x H x W buffer.
        h, w = x.shape[-2:]
        padded = F.pad(x, (self.radius,) * 4, value=padding)
        for i in range(self.width):
            for j in range(self.width):
                yield padded[..., i:i + h, j:j + w]

    def _reverse(self, edges, padding=0.):
        # Incoming cost at (q, -d) = outgoing cost at (q-d, d).
        last = self.width ** 2 - 1
        return torch.cat([view[:, last-i:last-i+1]
                          for i, view in enumerate(self._shifts(edges, padding))], dim=1)

    def _scores(self, a, b):
        cost = torch.stack([(a * shifted).sum(1) for shifted in self._shifts(b)], dim=1)
        valid = torch.cat(list(self._shifts(cost.new_ones(1, 1, *cost.shape[-2:]))), dim=1)
        if self.use_smoothing:
            def pool(x):
                return F.avg_pool2d(x, 3, stride=1, padding=1)
            # Residual spatial prior, separately for each displacement. Include
            # only valid neighbor pairs even for tiny windows touching a corner.
            smoothed = pool(cost) / pool(valid).clamp_min(1.e-6)
            logits = (torch.lerp(cost, smoothed, self.smoothing.sigmoid()) - 0.65)
        else:
            logits = cost - 0.65
        logits = logits * self.log_scale.clamp(0., math.log(32.)).exp()
        return cost, logits.masked_fill(valid == 0, -torch.inf)

    def _opposite_neighbors(self, field):
        # Gather the other side's *single per-pixel* dual variable for every
        # incident edge. Only scalar fields are ever unfolded.
        x, y = field.chunk(2)
        return F.unfold(torch.cat((y, x)), self.width, padding=self.radius).reshape(
            field.shape[0], -1, *field.shape[-2:])

    def _solve(self, logits):
        """Sparse partial Sinkhorn with symmetric, damped log-domain updates.

        The additional terms exp(alpha + u_i) and exp(alpha + v_j) are slack
        variables in the row and column constraints. No global bin budget is
        required. The two directions share a capacity *across* local windows.
        """
        rev = self._reverse(logits, padding=-torch.inf)
        scores = torch.cat((logits, rev))
        if self.independent:
            # Ablation without coupling between overlapping neighborhoods.
            outlet = self.dustbin.float().expand_as(scores[:, :1])
            p = torch.cat((scores, outlet), dim=1).softmax(dim=1)
            return p[:, :-1], p[:, -1:]
        dual = torch.zeros_like(scores[:, :1])
        alpha = self.dustbin.float()
        for _ in range(self.iterations):
            edges = scores + self._opposite_neighbors(dual)
            update = -torch.logaddexp(edges.logsumexp(1, keepdim=True), alpha)
            dual = 0.5 * (dual + update)
        log_p = scores + dual + self._opposite_neighbors(dual)
        # Truncation can leave marginal error. Scale each edge by the larger
        # endpoint overload, then assign the remaining capacity to its outlet.
        overload = torch.logaddexp(log_p.logsumexp(1, keepdim=True), dual + alpha).clamp_min(0.)
        correction = torch.maximum(overload, self._opposite_neighbors(overload))
        plan = (log_p - correction).exp()
        unmatched = (1. - plan.sum(1, keepdim=True)).clamp(0., 1.)
        return plan, unmatched

    def forward(self, s1, s2):
        if s1.ndim != 4 or s1.shape != s2.shape:
            raise ValueError("LCMM needs two equal BCHW tensors")
        with torch.autocast(device_type=s1.device.type, enabled=False):
            a, b = (F.normalize(s.float(), dim=1, eps=1.e-4) for s in (s1, s2))
            sim, logits = self._scores(a, b)
            plan, unmatched = self._solve(logits)
            u1, u2 = unmatched.chunk(2)

            # Condition before warping so the gate accounts for mass only once.
            mass = plan.sum(1, keepdim=True)
            q = plan / mass.clamp_min(1.e-6)
            weight = torch.where(mass >= 1.e-6, mass.clamp(max=1.), 0.)
            if self.mrrm is not None:
                # Both grids have the same border geometry for all samples.
                counts = logits[:1].isfinite().sum(1, keepdim=True).float()
                weight = self.mrrm(q, weight, counts)

            source = torch.cat((a, b))
            warped = torch.zeros_like(source)
            for k, shifted in enumerate(self._shifts(torch.cat((b, a)))):
                warped = torch.addcmul(warped, shifted, q[:, k:k+1])
            r1, r2 = (source - warped).abs().chunk(2)
            w1, w2 = weight.chunk(2)
            direct = (a - b).abs()
            residual = .5 * (torch.lerp(direct, r1, w1) + torch.lerp(direct, r2, w2))

            cost = (plan * (1. - torch.cat((sim, self._reverse(sim))))).sum(1, keepdim=True)
            c1, c2 = cost.chunk(2)
            fused = torch.cat((residual, .5 * (c1+c2), .5 * (u1+u2), (u1-u2).abs()), 1)
        match = self.readout(fused.to(s1.dtype))
        return match, u1.to(s1.dtype), u2.to(s2.dtype)
