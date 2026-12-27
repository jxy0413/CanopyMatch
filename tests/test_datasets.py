"""CPU-only checks for paired reading, split membership and source label semantics."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from datasets import build_dataset, read_pair
from tools.prepare_public import _LISTS, direction


class DatasetTests(unittest.TestCase):
    def test_direction(self):
        # 4 -> 0 is tree-to-bare-ground in LsSCD-Ex. 0 is valid at either date.
        a = np.array([[4, 4, 0, 3, 1, 7]], np.uint8)
        b = np.array([[4, 0, 4, 4, 7, 5]], np.uint8)
        np.testing.assert_array_equal(direction(a, b, "lsscd_ex"), [[0, 1, 2, 2, 0, 0]])
        a = np.array([[4, 0, 1, 3, 5]], np.uint8)
        b = np.array([[1, 0, 4, 2, 3]], np.uint8)
        np.testing.assert_array_equal(direction(a, b, "second"), [[1, 0, 2, 0, 0]])
        with self.assertRaises(ValueError):
            direction(a, np.zeros_like(a), "second")

    def test_protocol_splits(self):
        for name, counts in [("lsscd_ex", (960, 160, 480)), ("second", (2375, 593, 1694))]:
            seen = set()
            for part, n in zip(("train", "val", "test"), counts):
                ids = (_LISTS / name / f"{part}.txt").read_text().splitlines()
                self.assertEqual(len(ids), n)
                self.assertEqual(len(set(ids)), n)
                groups = set(ids)
                if name == "lsscd_ex":
                    groups = {int(Path(key).stem.split("_")[1]) for key in ids}
                    self.assertEqual(len(groups) * 16, n)
                self.assertFalse(seen & groups)
                seen.update(groups)

    def test_pair_and_augmentation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("T1", "T2", "labels", "splits"):
                (root / name).mkdir()
            (root / "splits/train.txt").write_text("example\n")
            rng = np.random.default_rng(0)
            rgb = rng.integers(0, 256, (512, 512, 3), np.uint8)
            target = (rgb[:, :, 0] % 3).copy()
            for name in ("finetree", "second", "lsscd_ex"):
                fine = name == "finetree"
                filename = "example.tif" if fine else "example.png"
                a, b = root / "T1" / filename, root / "T2" / filename
                for path, nir in [(a, 0), (b, 255)]:
                    array = np.dstack((rgb, np.full(rgb.shape[:2], nir, np.uint8))) if fine else rgb
                    Image.fromarray(array).save(path)
                y = target.copy()
                if fine:
                    y[0, :2] = [254, 255]
                Image.fromarray(y).save(root / "labels/example.png")
                left, right = read_pair(a, b)
                self.assertTrue(torch.equal(left, right))
                ds = build_dataset(name, root, "train", augment=True, crop_size=64)
                t1, t2, label = ds[0]
                self.assertEqual(tuple(t1.shape), (3, 64, 64))
                self.assertTrue(torch.equal(t1, t2))
                recovered = ((t1[0] * 0.229 + 0.485) * 255).round().long() % 3
                self.assertTrue(torch.equal(recovered[label != 255], label[label != 255]))
                if fine:
                    original = build_dataset(name, root, "train")[0][2]
                    self.assertEqual(original[0, :2].tolist(), [255, 255])


if __name__ == "__main__":
    unittest.main()
