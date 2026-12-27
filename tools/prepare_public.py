"""Convert local SECOND or LsSCD-Ex sources to CanopyMatch direction labels."""
import argparse
from collections import Counter
import io
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np
from PIL import Image

_LISTS = Path(__file__).resolve().parents[1] / "datasets" / "splits"
# Histograms of [no target change, loss, gain] in the fixed experimental splits.
_EXPECTED = {
    "second": {
        "train": (603548705, 8578600, 10464695),
        "val": (150216800, 2364606, 2869986),
        "test": (433474523, 4828469, 5768944),
    },
    "lsscd_ex": {
        "train": (245841637, 4508144, 1308459),
        "val": (41008490, 718674, 215876),
        "test": (122979487, 1992095, 857538),
    },
}


def direction(first, second, dataset):
    """Map tree occupancy at two dates to class 1 (loss), 2 (gain) or 0."""
    if dataset not in _EXPECTED or first.ndim != 2 or first.shape != second.shape:
        raise ValueError("Expected paired single-channel semantic masks and a known dataset")
    if any(x.dtype != np.uint8 or x.max() > (6 if dataset == "second" else 7)
           for x in (first, second)):
        raise ValueError("Unexpected semantic class IDs")
    # In SECOND, 0 marks unchanged pixels on both dates. In LsSCD-Ex, 0 is bare land.
    if dataset == "second" and not np.array_equal(first == 0, second == 0):
        raise ValueError("Unpaired unchanged masks in SECOND")
    before, after = first == 4, second == 4
    return np.where(before & ~after, 1, np.where(after & ~before, 2, 0)).astype(np.uint8)


def _read_png(data, mode, key):
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG" or image.size != (512, 512) or image.mode != mode:
            raise ValueError(f"{key}: expected a 512 x 512 {mode} PNG")
        return np.array(image)


def _second_rows(source, membership):
    shards = sorted(source.glob("*.parquet"))
    if not shards:
        # Flat local layout for already extracted, integer-indexed SECOND files.
        for key in membership:
            yield key, [(source / folder / key).read_bytes()
                        for folder in ("im1", "im2", "label1", "label2")]
        return
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("Install pyarrow to read SECOND Parquet files") from exc
    fields = ["t1_image", "t2_image", "t1_mask", "t2_mask"]
    for path in shards:
        reader = pq.ParquetFile(path)
        for batch in reader.iter_batches(8, columns=["image_name"] + fields):
            for row in batch.to_pylist():
                key = row["image_name"]
                if key not in membership or path.name.split("-")[0] != (
                        "test" if membership[key] == "test" else "train"):
                    raise ValueError(f"{key}: unexpected official split in {path.name}")
                yield key, [row[field]["bytes"] for field in fields]


def _lsscd_rows(source, membership):
    folders = ("2013/images", "2015/images", "2013/semantic_masks", "2015/semantic_masks")
    with ZipFile(source) as archive:
        for key, part in membership.items():
            original = "test" if part == "test" else "train"
            yield key, [archive.read(f"{original}/{folder}/{key}") for folder in folders]


def prepare(dataset, source, output):
    """Write a new dataset only after every input and all label histograms pass."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    expected = _EXPECTED[dataset]
    membership = {}
    for part, counts in expected.items():
        path = _LISTS / dataset / f"{part}.txt"
        names = path.read_text(encoding="utf-8").splitlines()
        if len(names) * 512 * 512 != sum(counts):
            raise ValueError(f"{path}: wrong sample count")
        for key in names:
            if key in membership or not key.endswith(".png") or Path(key).name != key:
                raise ValueError(f"Invalid or duplicated sample {key!r}")
            membership[key] = part

    output.parent.mkdir(parents=True, exist_ok=True)
    reader = _second_rows if dataset == "second" else _lsscd_rows
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "pairs"
        for folder in ("T1", "T2", "labels", "splits"):
            (stage / folder).mkdir(parents=True)
        hist = {s: np.zeros(3, dtype=np.int64) for s in expected}
        seen = set()
        counts = Counter()
        for key, (x, y, a, b) in reader(source, membership):
            if key not in membership or key in seen:
                raise ValueError(f"Unexpected or repeated source sample {key!r}")
            seen.add(key)
            part = membership[key]
            counts[part] += 1
            target = direction(_read_png(a, "L", key), _read_png(b, "L", key), dataset)
            hist[part] += np.bincount(target.ravel(), minlength=3)
            for name, data in (("T1", x), ("T2", y)):
                _read_png(data, "RGB", key)
                (stage / name / key).write_bytes(data)
            Image.fromarray(target).save(stage / "labels" / key)
            if len(seen) % 500 == 0:
                print(f"Converted {len(seen)}/{len(membership)}", flush=True)
        if seen != membership.keys():
            raise ValueError(f"Missing {len(membership) - len(seen)} source pairs")
        for part, reference in expected.items():
            if tuple(hist[part]) != reference:
                raise ValueError(f"{part}: unexpected class counts {hist[part]}. Check source version and tree ID.")
            ids = [Path(k).stem for k, split in membership.items() if split == part]
            (stage / "splits" / f"{part}.txt").write_text(
                "".join(f"{key}\n" for key in ids), encoding="utf-8")
            print(part, counts[part], "pairs, background/loss/gain pixels", hist[part].tolist())
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(_EXPECTED))
    parser.add_argument("source", type=Path, help="SECOND shard folder or LsSCD-Ex 512.zip")
    parser.add_argument("output", type=Path, help="A new directory")
    args = parser.parse_args()
    prepare(args.dataset, args.source, args.output)
