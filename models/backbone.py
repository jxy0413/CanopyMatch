"""Load the ChangeMamba SCD architecture and optionally its VMamba-Small weights."""
from pathlib import Path
from types import SimpleNamespace

from torch import nn


def build_backbone(num_classes, pretrained):
    """Import the external dependency only when building the entire network."""
    try:
        import selective_scan_cuda_oflex  # noqa: F401
        from changedetection.checkpoints import load_encoder_pretrained_weights
        from changedetection.configs import config
        from changedetection.models.ChangeMambaSCD import ChangeMambaSCD
        from changedetection.script.script_utils import get_vssm_kwargs
    except (ImportError, OSError) as exc:
        raise ImportError(
            "CanopyMatch needs the pinned ChangeMamba checkout and the "
            f"selective_scan_cuda_oflex extension. See docs/BACKBONE.md. {exc}"
        ) from exc

    path = Path(config.__file__).parent / "vssm1/vssm_small_224.yaml"
    cfg = config.get_config(SimpleNamespace(cfg=str(path), opts=None))
    kwargs = get_vssm_kwargs(cfg)
    if list(kwargs["depths"]) != [2, 2, 15, 2] or kwargs["forward_type"] != "v3noz":
        raise ValueError(f"Expected the VMamba-Small v3noz configuration in {path}")

    net = ChangeMambaSCD(output_cd=2, output_clf=3, pretrained=None, **kwargs)
    if pretrained is not None:
        info = load_encoder_pretrained_weights(net.encoder, str(pretrained))
        expected = {f"outnorm{i}.{p}" for i in range(4) for p in ("weight", "bias")}
        if (set(info["missing_keys"]) != expected or info["mismatched_keys"]
                or any(not k.startswith("classifier.") for k in info["unexpected_keys"])):
            raise ValueError(f"Incompatible VMamba-Small encoder checkpoint. {info}")
    if num_classes == 5:
        # Initialize the original endpoint head first to preserve the training RNG.
        net.aux_clf = nn.Conv2d(net.aux_clf.in_channels, 4, 1)
    return net
