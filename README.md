<h1 align="center"><img src="assets/mark.svg" alt="" width="32" height="32"> CanopyMatch</h1>
<p align="center"><strong>Local Competitive Matching for Fine-Grained Tree Cover Change Detection<br> in High-Resolution Imagery</strong></p>

<p align="center">
  Xiangyu&nbsp;Jia · Zhibo&nbsp;Chen · Xinpeng&nbsp;Zhang · Liping&nbsp;Mu · Xiaojing&nbsp;Xue<br>
  Yongjun&nbsp;Zhao · Shaoxiang&nbsp;Ji · Shengyi&nbsp;Zhang · Chenyang&nbsp;Liu<br>
  <em>Beijing Forestry University</em>
</p>

<p align="center">
  <a href="#finetree-cd">FineTree-CD</a> ·
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#training">Training</a> ·
  <a href="#inference">Inference</a>
</p>

[![Two NAIP acquisitions of a forest edge in Virginia and the FineTree-CD reference map showing loss to hard surfaces, bare ground and low vegetation.](assets/finetree-pair.png)](assets/finetree-pair.png)

*Virginia, USA · FineTree-CD validation pair `S047_R06C05` · Imagery courtesy of USDA NAIP.*

A forest clearing can still look green when grasses replace trees. A surviving crown can appear to move between aerial images. **CanopyMatch** compares local canopy structure across dates, estimates which correspondences to trust and identifies the ground cover visible after tree loss.

## FineTree-CD

Open [docs/index.html](docs/index.html) locally to compare three aerial scenes, or browse all 4,000 pairs in the [dataset explorer](docs/dataset/index.html). The interactive pages work offline with the full repository. Training uses the separate FineTree-CD archive.

[**Download FineTree-CD v1.0 from Zenodo**](https://zenodo.org/records/25673455) · 6.12 GB · DOI [10.5281/zenodo.25673455](https://doi.org/10.5281/zenodo.25673455)

The benchmark contains **4,000 image pairs** from **214 sites** across **24 US states**. Each 512 × 512 patch covers 307.2 m × 307.2 m at a ground sampling distance of 0.6 m. The source imagery includes red, green, blue and near-infrared bands. The model uses RGB.

| Split | Sites | Pairs with change | Hard negatives | Total pairs |
|---|---:|---:|---:|---:|
| Training | 147 | 1,958 | 842 | 2,800 |
| Validation | 34 | 421 | 179 | 600 |
| Test | 33 | 421 | 179 | 600 |

Labels distinguish **no target change** (0), loss to **hard surfaces** (1), **bare ground** (2) or **low vegetation** (3), and **tree cover gain** (4). The five-class task excludes codes 254 and 255. Hard negatives can contain substantial changes outside tree cover.

See [Data preparation](docs/DATASETS.md) for directory layouts, split counts and the three-class mapping used for SECOND and LsSCD-Ex. Obtain each benchmark separately.

<details>
<summary><strong>Image examples</strong> · Canopy loss, apparent displacement and competing matches</summary>
<p>In the last row, two source locations prefer the same surviving crown. An unconstrained match could hide a genuine clearing.</p>
<a href="assets/Fig01.png"><img src="assets/Fig01.png" alt="Aerial image pairs and magnified examples of tree loss to low vegetation, shifted crowns and a shared match candidate."></a>
</details>

## Method

[![CanopyMatch architecture with dual-date feature extraction, local structure matching, reliability-guided residual mixing and semantic change decoding.](assets/Fig04.png)](assets/Fig04.png)

| Component | Role |
|---|---|
| [SADM](models/sadm.py) | Separate appearance from canopy texture with local energy normalization and spatial gradients. |
| [LCMM](models/lcmm.py) | Match local structural descriptors under a shared target capacity. Unmatched evidence can remain unassigned. |
| [MRRM](models/mrrm.py) | Use matched mass, conditional entropy and neighborhood displacement agreement to weight direct and aligned differences. |

The [network](models/canopymatch.py) injects matching residuals at strides 4 and 8. The [prediction and loss functions](models/readout.py) combine a change decision with ordered semantic predictions to resolve tree loss, its subsequent cover and tree gain.

## Results

Each dataset has its own model. The reported checkpoint maximizes validation foreground mIoU within 50 epochs. Foreground means exclude class 0.

| Dataset | Classes | Epoch | mIoU (%) | mF1 (%) | Configuration |
|---|---:|---:|---:|---:|---|
| FineTree-CD | 5 | 25 | **80.29** | **88.85** | [finetree.yaml](configs/finetree.yaml) |
| SECOND | 3 | 10 | 26.15 | 41.43 | [second.yaml](configs/second.yaml) |
| LsSCD-Ex | 3 | 9 | 20.80 | 32.71 | [lsscd_ex.yaml](configs/lsscd_ex.yaml) |

On FineTree-CD, the model detected **192 of 273** loss objects in the 25–100 m² bin under one-to-one matching. The false positive rate over valid pixels in 179 hard negatives was **0.288%**.

[![Comparison with eight selected baselines on five FineTree-CD examples, including development, mixed losses, a small clearing and canopy gain.](assets/Fig07.png)](assets/Fig07.png)

*FineTree-CD test predictions. Dashed boxes identify the same region in each column. Select the figure for the full-resolution comparison.*

<details>
<summary><strong>Continuous mapping</strong> · 4,096 × 4,096 scene in Georgia</summary>
<p>The top row compares the two acquisitions, the refined reference and the CanopyMatch mosaic. Enlargements below distinguish missed changes, false alarms and incorrect transition classes.</p>
<a href="assets/Fig10.png"><img src="assets/Fig10.png" alt="Scene S071 in Georgia, with CanopyMatch predictions and four methods' spatial errors at the residential boundary and forest edges."></a>
</details>

## Evaluation

**Score existing prediction masks on CPU.** Supply one 512 × 512 class-index PNG per test ID in a flat directory. Run the commands below from the repository root. Set `DATA` to your extracted FineTree-CD directory.

```bash
DATA=../FineTree-CD_v1.0
python -m pip install -r requirements-eval.txt
python evaluate.py --data "$DATA" --dataset finetree --split test \
  --predictions predictions/finetree --output scores.json
```

The standalone [evaluator](evaluate.py) uses NumPy, Pillow and SciPy. It checks the mask inventory and reports pixel scores, object recall and hard-negative false positives. The [evaluation protocol](docs/METRICS.md) explains the assignment rules, area bins and valid pixels used for merged loss IoU.

## Installation

Full-network training and inference require Linux, an NVIDIA GPU and a compatible CUDA toolkit. The reference environment uses Python 3.12, PyTorch 2.7.1 and CUDA 12.8.

```bash
conda env create -f environment.yml
conda activate canopymatch
```

Alternatively, install the dependencies in a clean Python 3.12 environment.

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

**Complete the [backbone and CUDA extension setup](docs/BACKBONE.md)** for your GPU. Run the module-level tests with the base Python and PyTorch dependencies.

```bash
python -m unittest discover -s tests -v
```

## Training

Download the [VMamba-Small encoder](https://zenodo.org/records/14037769) to `weights/`. The trainer verifies the encoder checksum and split IDs before training. It selects checkpoints using validation data only.

```bash
DATA=../FineTree-CD_v1.0
ENCODER=weights/vssm_small_0229_ckpt_epoch_222.pth
python train.py --config configs/finetree.yaml --data "$DATA" \
  --pretrained "$ENCODER" --output runs/finetree
```

Use `--resume` in place of `--pretrained "$ENCODER"` to restore `last.pt` from the same run. Training saves the resolved configuration, per-epoch records, `best.pt` and `last.pt`. The source archive excludes the benchmark files and model weights.

| Setting | Reference value |
|---|---|
| Inputs | 512 × 512 RGB in chronological order, shared rotations and flips |
| Optimizer | AdamW with learning rate 0.0001 and weight decay 0.005 |
| Schedule | Halve the learning rate every 10,000 updates |
| Precision and batch | BF16 autocast, four pairs per update, gradient norm clipped at 10 |
| Selection | Highest validation foreground mIoU over 50 epochs, first epoch in a tie |
| Seed | 20261220 with a per-epoch offset for training |

For the public datasets, first follow the [conversion instructions](docs/DATASETS.md). Use `--config configs/second.yaml --data data/second` or `--config configs/lsscd_ex.yaml --data data/lsscd_ex`, and a fresh output directory for each run.

## Inference

**Evaluate a checkpoint.** The test command exports class-index PNGs to `masks/` and checks that their confusion matrix matches the in-memory predictions.

```bash
DATA=../FineTree-CD_v1.0
python test.py --config configs/finetree.yaml --data "$DATA" \
  --checkpoint runs/finetree/best.pt --output runs/finetree/test
```

**Predict one pair.** Pass the earlier acquisition as `--t1` and the later one as `--t2`. The output is an 8-bit class-index PNG.

```bash
python inference.py --config configs/finetree.yaml \
  --checkpoint runs/finetree/best.pt \
  --t1 "$DATA/T1/S014_R01C03.tif" --t2 "$DATA/T2/S014_R01C03.tif" \
  --output prediction.png
```

## Ablations

Use the same architecture options for training, testing and inference. The full model uses `--variant abc --radii 2 1 --iterations 5`.

| Experiment | Options |
|---|---|
| Incremental components | `--variant base`, `a`, `ab` or `abc` |
| Structure and appearance | `--variant no_energy` or `no_gradients` |
| Matching | `--variant independent` or `no_smoothing` |
| Reliability | `--variant aligned_only`, `ab` (mass only) or `no_agreement` |
| Matching scales | `--variant stride4_only` or `stride8_only` |
| Search radius at strides 4 and 8 | `--radii 1 1`, `--radii 2 1`, `--radii 2 2` or `--radii 4 2` |

## Attribution

CanopyMatch builds on [ChangeMamba](https://github.com/ChenHongruixuan/ChangeMamba) and [VMamba](https://github.com/MzeroMiko/VMamba). See [backbone setup](docs/BACKBONE.md) for the pinned upstream revision and [NOTICE](NOTICE) for attribution.

Aerial imagery in these examples comes from the [USDA National Agriculture Imagery Program](https://catalog.data.gov/dataset/national-agriculture-imagery-program-naip-imagery). Figures, reference masks and model comparisons are from the CanopyMatch and FineTree-CD project.
