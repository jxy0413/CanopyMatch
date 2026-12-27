"""Load matching T1/T2 crops without resampling or reversing acquisition order."""
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)[:, None, None]
_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)[:, None, None]


def _rgb(path):
    with Image.open(path) as image:
        if image.mode not in ("RGB", "RGBX", "RGBA"):
            raise ValueError(f"{path}: expected RGB or RGBN, got {image.mode}")
        # NAIP's fourth channel is NIR. Never composite it as transparency.
        return np.asarray(image)[..., :3].transpose(2, 0, 1)


def _normalize(rgb):
    x = torch.from_numpy(rgb.copy(order="C")).float()
    return x.div_(255).sub_(_MEAN).div_(_STD)


def read_pair(path1, path2):
    """Load registered RGB images or RGBN TIFFs as normalized float32 CHW tensors."""
    a, b = _rgb(path1), _rgb(path2)
    if a.shape != b.shape:
        raise ValueError(f"Mismatched image sizes: {a.shape} and {b.shape}")
    return _normalize(a), _normalize(b)


def _label(path, fine):
    with Image.open(path) as image:
        if image.mode != "L":
            raise ValueError(f"{path}: expected an 8-bit single-channel mask")
        y = np.array(image)
    if fine:
        y[y == 254] = 255  # Unknown post-loss class is ignored in the five-class task.
        if ((y > 4) & (y != 255)).any():
            raise ValueError(f"{path}: invalid FineTree-CD label")
    elif y.max() > 2:
        raise ValueError(f"{path}: expected direction codes 0, 1, 2")
    return y


class _PairedDataset(Dataset):
    def __init__(self, name, root, split, augment, crop_size):
        if name not in ("finetree", "second", "lsscd_ex"):
            raise ValueError(f"Unknown dataset {name!r}")
        if split not in ("train", "val", "test") or (augment and split != "train"):
            raise ValueError("Use train, val or test. Augmentation is training-only.")
        if type(crop_size) is not int or not 1 <= crop_size <= 512:
            raise ValueError("crop_size must be an integer in [1, 512]")
        self.root = Path(root).expanduser()
        self.fine = name == "finetree"
        self.augment = augment
        self.crop_size = crop_size
        path = self.root / "splits" / f"{split}.txt"
        self.ids = path.read_text(encoding="utf-8-sig").splitlines()
        if (not self.ids or len(set(self.ids)) != len(self.ids)
                or any(not re.fullmatch(r"[A-Za-z0-9_-]+", key) for key in self.ids)):
            raise ValueError(f"{path}: expected unique, extensionless sample IDs")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        key = self.ids[index]
        filename = key + (".tif" if self.fine else ".png")
        a, b = (_rgb(self.root / folder / filename) for folder in ("T1", "T2"))
        mask = _label(self.root / "labels" / f"{key}.png", self.fine)
        if not (a.shape[1:] == b.shape[1:] == mask.shape == (512, 512)):
            raise ValueError(f"{key}: expected registered 512 x 512 inputs and labels")

        size = self.crop_size
        row = col = (512 - size) // 2
        symmetry = 0
        if self.augment:
            # Preserve the original RNG sequence, including the size-512 draw on FineTree.
            if self.fine or size < 512:
                row, col = torch.randint(513 - size, (2,)).tolist()
            symmetry = torch.randint(8, ()).item()

        def transform(array):
            array = array[..., row:row + size, col:col + size]
            if symmetry & 4:
                array = np.flip(array, axis=-1 if self.fine else -2)
            return np.rot90(array, symmetry & 3, axes=(-2, -1))

        y = torch.from_numpy(transform(mask).copy(order="C")).long()
        return _normalize(transform(a)), _normalize(transform(b)), y


def build_dataset(name, root, split, augment=False, crop_size=512):
    """Return a dataset of (T1, T2, label) with aligned spatial transforms and a list of ids."""
    return _PairedDataset(name, root, split, augment, crop_size)
