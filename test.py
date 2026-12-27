"""Run a frozen model on a complete validation or test split."""
import argparse
from pathlib import Path

from engine import (add_options, build_split, configure_device, load_trained,
                    read_config, score_split, write_json)
from evaluate import evaluate


def run(args):
    cfg = read_config(args)
    data = build_split(args.data, cfg, args.split)
    device = configure_device(cfg)
    model = load_trained(cfg, args.checkpoint, device)
    masks = args.output / "masks"
    masks.mkdir(exist_ok=False, parents=True)
    result = score_split(model, data, cfg, device, masks)
    # Verify that the exported masks give exactly the same counts as the forward pass.
    report = evaluate(args.data, masks, cfg["dataset"], args.split)
    if report["matrix_gt_rows"] != result["matrix_gt_rows"]:
        raise RuntimeError("Saved predictions do not match the in-memory confusion matrix")
    report["config"] = cfg
    write_json(args.output / "scores.json", report)
    print(f"{args.split} | mIoU {report['miou']:.4f}% | mF1 {report['mf1']:.4f}%")
    print(args.output / "scores.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
