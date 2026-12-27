"""Evaluate a complete directory of class-index PNGs on CPU."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from metrics import confusion_matrix, scores


DATASETS = {"finetree": 5, "second": 3, "lsscd_ex": 3}


def _read_mask(path):
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode not in ("L", "P") or image.size != (512, 512):
            raise ValueError(f"{path}: expected a 512 by 512 class-index PNG (L or P)")
        return np.asarray(image)


def evaluate(data, predictions, dataset, split):
    """Return split-wide metrics. Require an exact one-to-one mask inventory."""
    root, predictions = Path(data), Path(predictions)
    split_file = root / "splits" / f"{split}.txt"
    raw = split_file.read_bytes()
    ids = raw.decode("utf-8-sig").splitlines()
    if not ids or any(not x or Path(x).name != x or x.strip() != x for x in ids):
        raise ValueError(f"{split_file}: expected a flat list of nonempty patch IDs")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{split_file}: duplicate patch IDs")
    expected = {f"{x}.png" for x in ids}
    actual = {p.name for p in predictions.iterdir() if p.suffix.lower() == ".png" and p.is_file()}
    if expected != actual:
        missing, extra = sorted(expected - actual), sorted(actual - expected)
        raise ValueError(
            f"Prediction files differ from split. Missing {len(missing)} {missing[:3]}, "
            f"unexpected {len(extra)} {extra[:3]}"
        )
    n = DATASETS[dataset]
    patch_metrics = None
    if dataset == "finetree":
        from metrics.objects import PatchMetrics
        patch_metrics = PatchMetrics()
    total = np.zeros((n, n), dtype=np.int64)
    for key in ids:
        y = _read_mask(root / "labels" / f"{key}.png")
        p = _read_mask(predictions / f"{key}.png")
        try:
            matrix = confusion_matrix(y, p, n)
        except ValueError as error:
            raise ValueError(f"{key}: {error}") from error
        total += matrix
        if patch_metrics is not None:
            patch_metrics.add(y, p, matrix)
    if not total.sum():
        raise ValueError("Split has no valid reference pixels")
    result = {
        "dataset": dataset,
        "split": split,
        "split_sha256": sha256(raw).hexdigest(),
        "patches": len(ids),
        "units": "percent",
        **scores(total),
    }
    if patch_metrics is not None:
        result.update(patch_metrics.summary())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Root with labels/ and splits/")
    parser.add_argument("--predictions", type=Path, required=True, help="Flat directory of ID.png files")
    parser.add_argument("--dataset", choices=DATASETS, default="finetree")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--output", type=Path, help="Also save the full report as JSON")
    args = parser.parse_args()
    if args.output and args.output.suffix.lower() != ".json":
        parser.error("--output must be a .json file")
    try:
        report = evaluate(args.data, args.predictions, args.dataset, args.split)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
