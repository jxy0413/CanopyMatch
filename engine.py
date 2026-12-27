"""Shared configuration, checkpoints and ordered prediction for CanopyMatch."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
import yaml

from datasets import build_dataset
from metrics import scores
from models import CanopyMatch, VARIANTS, predict


N_CLASSES = {"finetree": 5, "second": 3, "lsscd_ex": 3}
MODEL_KEYS = ("num_classes", "variant", "radii", "iterations")


def add_options(parser):
    parser.add_argument("--config", type=Path, required=True, help="Dataset YAML configuration")
    parser.add_argument("--variant", choices=VARIANTS, help="Override the model variant")
    parser.add_argument("--radii", type=int, nargs=2, metavar=("R4", "R8"))
    parser.add_argument("--iterations", type=int, help="Matching solver iterations")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int, help="Override both loader worker counts")
    parser.add_argument("--precision", choices=("bf16", "fp32"))


def read_config(args):
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("dataset") not in N_CLASSES:
        raise ValueError("Unknown dataset key")
    if N_CLASSES[cfg["dataset"]] != cfg["num_classes"]:
        raise ValueError("Dataset and target class count do not agree")
    for key in ("variant", "radii", "iterations", "batch_size", "precision"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.workers is not None:
        cfg["train_workers"] = cfg["eval_workers"] = args.workers
    if (cfg["variant"] not in VARIANTS or cfg["precision"] not in ("bf16", "fp32")
            or len(cfg["radii"]) != 2 or min(cfg["radii"]) < 0
            or min(cfg["batch_size"], cfg["epochs"], cfg["step_size"], cfg["iterations"]) < 1
            or min(cfg["train_workers"], cfg["eval_workers"]) < 0):
        raise ValueError("Invalid experiment configuration")
    return cfg


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def configure_device(cfg):
    if not torch.cuda.is_available():
        raise RuntimeError("The full network requires CUDA. For CPU scoring run evaluate.py.")
    if cfg["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 support required for the reference recipe. Use --precision fp32 to override.")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return torch.device("cuda")


def build_split(data, cfg, split):
    ds = build_dataset(cfg["dataset"], data, split, augment=(split == "train"))
    signature = hashlib.sha256("".join(key + "\n" for key in ds.ids).encode()).hexdigest()
    if cfg.get("split_sha256") and cfg["split_sha256"][split] != signature:
        raise ValueError(f"{split} IDs/order differ from the reference split. Check docs/DATASETS.md.")
    return ds


def loader(dataset, cfg, epoch=0):
    training = epoch > 0
    return DataLoader(
        dataset, batch_size=cfg["batch_size"], shuffle=training, drop_last=False,
        pin_memory=torch.cuda.is_available(),
        num_workers=cfg["train_workers" if training else "eval_workers"],
        generator=torch.Generator().manual_seed(cfg["seed"] + epoch),
    )


def write_json(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_checkpoint(path, obj):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def model_config(cfg):
    return {key: cfg[key] for key in MODEL_KEYS}


def load_trained(cfg, checkpoint, device):
    """Accept reference best.pt files and raw state dicts. Never drop unknown keys."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "config" in saved:
        previous = saved["config"]
        if previous["dataset"] != cfg["dataset"] or model_config(previous) != model_config(cfg):
            raise ValueError("Checkpoint dataset or architecture differs from the requested model")
    model = CanopyMatch(**model_config(cfg))
    model.load_state_dict(saved.get("model", saved), strict=True)
    return model.to(device).eval()


def forward(model, a, b, cfg):
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if cfg["precision"] == "bf16" else nullcontext()
    with ctx:
        return model(a, b)


@torch.inference_mode()
def score_split(model, dataset, cfg, device, output=None):
    """Aggregate pixel counts on-device. Optionally write class-index PNGs in ID order."""
    model.eval()
    n = cfg["num_classes"]
    cm = torch.zeros(n * n + 1, dtype=torch.long, device=device)
    count = 0
    for a, b, target in loader(dataset, cfg):
        a, b, target = (x.to(device, non_blocking=True) for x in (a, b, target))
        pred = predict(forward(model, a, b, cfg), n)
        index = torch.where(target == 255, n*n, target * n + pred).reshape(-1)
        cm.scatter_add_(0, index, torch.ones_like(index))
        if output is not None:
            for j, mask in enumerate(pred.to(torch.uint8).cpu().numpy()):
                Image.fromarray(mask).save(output / (dataset.ids[count + j] + ".png"))
        count += target.size(0)
    matrix = cm[:-1].view(n, n).cpu().numpy()
    if count != len(dataset) or matrix.sum() == 0:
        raise ValueError("Incomplete split or no valid target pixels")
    return {"patches": count, "units": "percent", **scores(matrix)}
