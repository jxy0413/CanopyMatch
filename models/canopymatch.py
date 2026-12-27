"""CanopyMatch with directional semantic heads and symmetric change evidence."""
import torch
from torch import nn
from torch.nn import functional as F

from .backbone import build_backbone
from .lcmm import LCMM
from .sadm import SADM


VARIANTS = (
    "base", "baseline", "a", "ab", "abc", "no_energy", "no_gradients",
    "independent", "no_smoothing", "aligned_only", "no_agreement",
    "stride4_only", "stride8_only",
)


class MatchingStage(nn.Module):
    """Run SADM on both dates, then project match evidence into the change branch."""

    def __init__(self, sadm, hidden, radius, iterations, variant, active):
        super().__init__()
        self.sadm = sadm
        channels = sadm.project.out_channels
        self.lcmm = LCMM(
            channels, radius, iterations,
            reliable=variant != "ab",
            independent=variant == "independent",
            smoothing=variant != "no_smoothing",
            aligned_only=variant == "aligned_only",
            agreement=variant != "no_agreement",
        )
        self.to_change = nn.Sequential(
            nn.Conv2d(channels + 2, hidden, 1, bias=False), nn.BatchNorm2d(hidden)
        )
        self.cd_scale = nn.Parameter(torch.tensor(0.1))
        if not active:
            # Remove only after initialization so both scales share the same
            # initial values across all ablations under a fixed random seed.
            self.lcmm = self.to_change = self.cd_scale = None

    def forward(self, x1, x2):
        enhanced, structure = self.sadm(torch.cat((x1, x2), dim=0))
        pair = enhanced.chunk(2, dim=0)
        if self.lcmm is None:
            return pair, None, None
        match, u1, u2 = self.lcmm(*structure.chunk(2, dim=0))
        evidence = torch.cat((match, 0.5 * (u1 + u2), (u1 - u2).abs()), dim=1)
        return pair, self.cd_scale * self.to_change(evidence), (u1, u2)


class CanopyMatch(nn.Module):
    """Return change logits and endpoint logits at the input resolution.

    num_classes selects the target scheme (5 for FineTree-CD, 3 for the
    public datasets). pretrained is an optional encoder checkpoint path.
    The optional maps are pairs of unmatched mass maps indexed by log2(stride).
    """

    def __init__(self, num_classes=5, pretrained=None, variant="abc",
                 radii=(2, 1), iterations=5):
        super().__init__()
        if num_classes not in (3, 5):
            raise ValueError("num_classes must be 3 or 5")
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}. Expected one of {VARIANTS}")
        if len(radii) != 2 or any(type(r) is not int or r < 0 for r in radii):
            raise ValueError("radii must contain two nonnegative integers")
        if type(iterations) is not int or iterations < 1:
            raise ValueError("iterations must be a positive integer")

        self.num_classes = num_classes
        self.variant = variant
        net = build_backbone(num_classes, pretrained)
        if variant in ("base", "baseline"):
            # Baseline checkpoints use unprefixed ChangeMamba state-dict keys.
            for name, child in net.named_children():
                self.add_module(name, child)
            self.scales = nn.ModuleDict()
            return

        self.base = net
        dims = net.encoder.dims
        hidden = net.main_clf_cd.in_channels
        if len(dims) != 4 or hidden != 128:
            raise ValueError("Expected four encoder scales and 128-channel change fusion")
        sadms = [
            SADM(dim, 64, energy=variant != "no_energy", gradients=variant != "no_gradients")
            for dim in dims[:2]
        ]
        # Keys are log2(stride), matching the official checkpoints.
        self.scales = nn.ModuleDict()
        for i, sadm in enumerate(sadms):
            inactive_variant = "stride8_only" if i == 0 else "stride4_only"
            active = variant not in ("a", inactive_variant)
            self.scales[str(i + 2)] = MatchingStage(
                sadm, hidden, radii[i], iterations, variant, active
            )

    def _decode_change(self, before, after, residuals):
        # Adapted from ChangeMamba's HierarchicalChangeDecoder.forward.
        # Inject the residual after fusion and before top-down smoothing.
        decoder = self.base.decoder_bcd
        previous = None
        for stage, i in enumerate(reversed(range(len(before)))):
            collected = []
            for mode in decoder.fusion_modes_by_stage[stage]:
                block = decoder.stage_blocks[stage][mode]
                collected.extend(decoder._collect_fusion_features(
                    mode, block, before[i], after[i]))
            current = decoder.fuse_layers[stage](torch.cat(collected, dim=1))
            if i in residuals:
                current = current + residuals[i]
            if previous is not None:
                current = decoder.smooth_layers[stage-1](decoder._upsample_add(previous, current))
            previous = current
        return previous

    def forward(self, a, b, return_maps=False):
        if a.ndim != 4 or a.shape != b.shape or a.shape[1] != 3:
            raise ValueError("Expected two equally sized BCHW RGB tensors")
        net = self.base if self.scales else self
        before, after = net.encoder(a), net.encoder(b)
        residuals, maps = {}, {}
        for key, stage in self.scales.items():
            i = int(key) - 2
            (before[i], after[i]), residual, endpoints = stage(before[i], after[i])
            if residual is not None:
                residuals[i] = residual
                if return_maps:
                    maps[int(key)] = endpoints
        change = (self._decode_change(before, after, residuals)
                  if residuals else net.decoder_bcd(before, after))
        outputs = (net.main_clf_cd(change), net.aux_clf(net.decoder_T1(before)),
                   net.aux_clf(net.decoder_T2(after)))
        outputs = tuple(F.interpolate(x, size=a.shape[-2:], mode="bilinear") for x in outputs)
        return (outputs, maps) if return_maps else outputs
