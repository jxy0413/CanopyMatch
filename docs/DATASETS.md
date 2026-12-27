# Data preparation

Training and evaluation use a **single dataset root** per experiment. Run commands from
the code repository. Originals of the public benchmarks are obtained separately from
their providers. Conversion reads local files, preserves RGB pixels and writes into
a new directory. It keeps pairs without tree changes.

| Dataset key | Train | Validation | Test | Targets |
|---|---:|---:|---:|---|
| `finetree` | 2,800 | 600 | 600 | 0–4, with 254 and 255 excluded |
| `second` | 2,375 | 593 | 1,694 | 0, 1, 2 |
| `lsscd_ex` | 960 | 160 | 480 | 0, 1, 2 |

## FineTree-CD

Point the loader at the extracted `FineTree-CD_v1.0` directory. It uses the first
three channels of each four-band NAIP TIFF in RGB order. The fourth band is NIR.
Labels are single-channel integer PNGs. The five classes are no target change (0),
loss to hard surfaces (1), loss to bare ground (2), loss to low vegetation (3)
and gain (4). The loader maps both uncertainty codes to 255 for the five-class task.

## SECOND

Use [SECOND](https://captain-whu.github.io/SCD/) with the
[version of the indexed mirror used for this protocol](https://huggingface.co/datasets/EVER-Z/torchange_second/tree/41cab0805a358377793da1d8ff1b6f3b44340e24/data).
Place all five train and three test Parquet files in one directory with their
original names. Install `pyarrow` for this conversion only.

```bash
python -m pip install pyarrow
python tools/prepare_public.py second originals/second/data data/second
```

Alternatively, pass a directory containing `im1/`, `im2/`, `label1/` and `label2/`,
each holding all 4,662 PNGs named by their source IDs. Use the same integer
encoding as the mirror. The paired labels use 0 for unchanged areas and 1–6
for water, ground, low vegetation, tree, building and playground, respectively.
Other distributions may assign a different ID to tree. The converter checks
the three histograms against the experiment counts and fails if they differ.

The [SCanNet split](https://github.com/DingLei14/SCanNet/tree/main/datasets/SECOND)
divides the 2,968 training pairs into training and validation. All 1,694 original
test pairs remain in the test split.

## LsSCD-Ex

Obtain `512.zip` from the [LsSCD-Ex release](https://zenodo.org/records/17765755).
Keep the archive intact. The converter reads both dates' integer semantic masks.

```bash
python tools/prepare_public.py lsscd_ex originals/lsscd/512.zip data/lsscd_ex
```

The 2013 and 2015 masks use 4 for tree and 0 for bare land. Transitions are
computed directly from the semantic masks, independently of the binary change
layer. Each parent scene contributes 16 patches. Validation uses training parents
10, 15, 26, 34, 37, 55, 60, 65, 71 and 75. All 30 official test parents stay in test.

## Public targets and layout

Both conversions assign 1 to tree-to-non-tree transitions, 2 to non-tree-to-tree
transitions and 0 elsewhere. The frozen lists under `datasets/splits/` preserve
the original PNG filenames and their order. The prepared datasets use
extensionless IDs in this layout.

```text
<data-root>/
    T1/<id>.png         # .tif for FineTree-CD
    T2/<id>.png         # .tif for FineTree-CD
    labels/<id>.png
    splits/train.txt
    splits/val.txt
    splits/test.txt
```

## Python API

```python
from datasets import build_dataset, read_pair

ds = build_dataset("finetree", "../FineTree-CD_v1.0", "test")
a, b, target = ds[0]
print(ds.ids[0], a.shape, b.shape, target.shape)
```

Each image is a normalized float32 CHW tensor. RGB values are scaled to [0, 1]
and standardized with ImageNet mean and standard deviation. Targets are int64
HW tensors. Use `read_pair(path1, path2)` for inference without a label. No spatial
resampling or date swapping occurs. During training, `augment=True` applies
one shared rotation and optional flip to both dates and their label. The
experiments use full 512 × 512 patches.
