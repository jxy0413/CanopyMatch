"""Predict one registered 512 x 512 pair and save an 8-bit class-index PNG."""
import argparse
from pathlib import Path

from PIL import Image
import torch

from datasets import read_pair
from engine import add_options, configure_device, forward, load_trained, read_config
from models import predict


@torch.inference_mode()
def run(args):
    if args.output.suffix.lower() != ".png" or args.output.exists():
        raise ValueError("Choose a new PNG path for --output")
    cfg = read_config(args)
    a, b = read_pair(args.t1, args.t2)
    if a.shape != (3, 512, 512):
        raise ValueError("Expected 512 x 512 registered inputs. No automatic resizing is applied.")
    device = configure_device(cfg)
    model = load_trained(cfg, args.checkpoint, device)
    outputs = forward(model, a[None].to(device), b[None].to(device), cfg)
    mask = predict(outputs, cfg["num_classes"])[0].byte().cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(args.output)
    print(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--t1", type=Path, required=True)
    parser.add_argument("--t2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
