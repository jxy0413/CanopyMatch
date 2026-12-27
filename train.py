"""Train from an encoder checkpoint or resume a CanopyMatch run."""
import argparse
from hashlib import sha256
from pathlib import Path

import torch

from engine import (add_options, build_split, configure_device, forward, loader,
                    model_config, read_config, save_checkpoint, score_split, seed_all, write_json)
from models import CanopyMatch, objective


ENCODER_SHA256 = "c540366e366d81acf69251810e7ea7268e0ca8bcb6843f3b773c1f0105bd30cb"


def learning_rate(cfg, step):
    """Zero-indexed global optimizer step, continuous across epoch boundaries."""
    return cfg["lr"] * cfg["lr_factor"] ** (step // cfg["step_size"])


def train_epoch(net, optimizer, ds, cfg, device, epoch):
    seed_all(cfg["seed"] + epoch)
    net.train()
    batches = loader(ds, cfg, epoch)
    total, seen = 0., 0
    for j, batch in enumerate(batches):
        a, b, y = (x.to(device, non_blocking=True) for x in batch)
        lr = learning_rate(cfg, (epoch - 1) * len(batches) + j)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss = objective(forward(net, a, b, cfg), y, cfg["num_classes"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, batch {j + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip_norm"], error_if_nonfinite=True)
        optimizer.step()
        total += loss.item() * len(y)
        seen += len(y)
        if j == 0 or (j + 1) % 50 == 0 or j + 1 == len(batches):
            print(f"Epoch {epoch}/{cfg['epochs']} | {j+1}/{len(batches)} | "
                  f"loss {total/seen:.5f} | lr {lr:.7g}", flush=True)
    return total / seen


def run(args):
    cfg = read_config(args)
    root = args.output
    if args.resume:
        if not (root / "last.pt").is_file():
            raise FileNotFoundError("Cannot resume without last.pt in --output")
    elif root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Use a fresh output directory or --resume: {root}")
    elif sha256(args.pretrained.read_bytes()).hexdigest() != ENCODER_SHA256:
        raise ValueError("Expected the reference VMamba-Small encoder. See docs/BACKBONE.md.")
    device = configure_device(cfg)
    seed_all(cfg["seed"])
    train = build_split(args.data, cfg, "train")
    val = build_split(args.data, cfg, "val")
    if set(train.ids) & set(val.ids):
        raise ValueError("Training and validation IDs overlap")
    net = CanopyMatch(**model_config(cfg), pretrained=args.pretrained).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    root.mkdir(exist_ok=True, parents=True)
    first, best, winner = 1, -1., 0
    if args.resume:
        state = torch.load(root / "last.pt", map_location="cpu", weights_only=True)
        if state["config"] != cfg:
            raise ValueError("Configuration differs from the saved run")
        net.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        first, best, winner = state["epoch"] + 1, state["best"], state["best_epoch"]
        if winner == state["epoch"]:
            save_checkpoint(root / "best.pt", {k: state[k] for k in ("model", "config", "epoch", "val")})
        del state
        saved = torch.load(root / "best.pt", map_location="cpu", weights_only=True)
        if saved["epoch"] != winner or saved["val"]["miou"] != best or saved["config"] != cfg:
            raise ValueError("best.pt does not match the saved run")
        del saved
    write_json(root / "config.json", cfg)
    for epoch in range(first, cfg["epochs"] + 1):
        train_loss = train_epoch(net, optimizer, train, cfg, device, epoch)
        metrics = score_split(net, val, cfg, device)
        if metrics["miou"] > best:
            best, winner = metrics["miou"], epoch
        record = dict(epoch=epoch, train_loss=train_loss, val=metrics, best_epoch=winner)
        write_json(root / f"val_{epoch:03d}.json", record)
        model_state = dict(model=net.state_dict(), epoch=epoch, config=cfg, val=metrics)
        save_checkpoint(root / "last.pt", dict(**model_state, optimizer=optimizer.state_dict(),
                                                best_epoch=winner, best=best))
        if winner == epoch:
            save_checkpoint(root / "best.pt", model_state)
        print(f"Validation mIoU {metrics['miou']:.4f}% | best {best:.4f}% at epoch {winner}", flush=True)
    print(f"Selected {root / 'best.pt'} using validation foreground mIoU. Run test.py for test metrics.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pretrained", type=Path, help="VMamba-Small encoder weights")
    source.add_argument("--resume", action="store_true", help="Resume from last.pt under --output")
    run(parser.parse_args())
