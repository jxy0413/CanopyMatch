"""Check the training and evaluation entry points without importing a CUDA extension."""
import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from engine import add_options, build_split, load_trained, read_config, score_split
from train import learning_rate, train_epoch, run

ROOT = Path(__file__).resolve().parents[1]


class TinyNet(nn.Module):
    """Small differentiable substitute for testing the three-head training loop."""
    def __init__(self, num_classes=5, **kwargs):
        super().__init__()
        width = 4 if num_classes == 5 else 3
        self.head = nn.Conv2d(6, 2 + 2 * width, 1)
        self.sizes = (2, width, width)

    def forward(self, a, b):
        return self.head(torch.cat([a, b], dim=1)).split(self.sizes, dim=1)


class Samples(torch.utils.data.Dataset):
    def __init__(self, n, split):
        self.n = n
        self.ids = [split + str(i) for i in range(3)]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        label = torch.arange(64).view(8, 8) % self.n
        label[0] = 255
        return torch.full((3, 8, 8), 0.1 * i), torch.ones(3, 8, 8), label


def options(name):
    parser = argparse.ArgumentParser()
    add_options(parser)
    return parser.parse_args(["--config", str(ROOT / "configs" / (name + ".yaml")),
                              "--workers", "0", "--batch-size", "2", "--precision", "fp32"])


class EngineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)

    def test_public_split_digests(self):
        for name in ("second", "lsscd_ex"):
            cfg = read_config(options(name))
            with tempfile.TemporaryDirectory() as tmp:
                split_dir = Path(tmp) / "splits"
                split_dir.mkdir()
                for s in ("train", "val", "test"):
                    file = s + ".txt"
                    source = ROOT / "datasets" / "splits" / name / file
                    ids = source.read_text().replace(".png", "")
                    (split_dir / file).write_text(ids)
                    self.assertEqual(len(build_split(tmp, cfg, s)), len(ids.splitlines()))
                    (split_dir / file).write_text(ids + "extra\n")
                    with self.assertRaises(ValueError):
                        build_split(tmp, cfg, s)

    def test_training_and_saved_masks(self):
        for name in ("finetree", "second"):
            cfg = read_config(options(name))
            self.assertEqual(learning_rate(cfg, 9999), 1.e-4)
            self.assertEqual(learning_rate(cfg, 10000), 5.e-5)
            ds = Samples(cfg["num_classes"], "train")
            net = TinyNet(cfg["num_classes"])
            opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"])
            start = net.head.weight.detach().clone()
            self.assertTrue(np.isfinite(train_epoch(net, opt, ds, cfg, "cpu", 1)))
            self.assertFalse(torch.equal(start, net.head.weight))
            with tempfile.TemporaryDirectory() as tmp:
                report = score_split(net, ds, cfg, "cpu", Path(tmp))
                self.assertEqual(np.sum(report["matrix_gt_rows"]), len(ds) * 7 * 8)
                for key in ds.ids:
                    with Image.open(Path(tmp) / (key + ".png")) as mask:
                        self.assertEqual(mask.mode, "L")
                        self.assertLess(np.asarray(mask).max(), cfg["num_classes"])

    def test_resume_and_selection(self):
        args = options("finetree")
        cfg = read_config(args)
        cfg["epochs"] = 2
        args.data = Path(".")
        args.resume = False
        with tempfile.TemporaryDirectory() as tmp:
            args.output = Path(tmp) / "run"
            args.pretrained = Path(tmp) / "test.pt"
            args.pretrained.write_bytes(b"")
            with (patch("train.read_config", return_value=cfg),
                  patch("train.configure_device", return_value="cpu"),
                  patch("train.CanopyMatch", TinyNet), patch("engine.CanopyMatch", TinyNet),
                  patch("train.ENCODER_SHA256", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
                  patch("train.build_split", side_effect=lambda r, c, s: Samples(5, s))):
                run(args)
                last = torch.load(args.output / "last.pt", weights_only=True)
                self.assertEqual(last["epoch"], 2)
                run_best = load_trained(cfg, args.output / "best.pt", "cpu")
                self.assertFalse(run_best.training)
                with self.assertRaises(ValueError):
                    load_trained(dict(cfg, variant="independent"), args.output / "best.pt", "cpu")
                args.resume, args.pretrained = True, None
                run(args)
