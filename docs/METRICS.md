# Evaluating predicted masks

The command runs on CPU with NumPy, Pillow and SciPy. It requires no trained model or GPU. Run it from the repository root.

```sh
python -m pip install numpy pillow "scipy>=1.8"
python evaluate.py --data ../FineTree-CD_v1.0 --dataset finetree --split test \
    --predictions predictions/finetree --output scores.json
```

For SECOND and LsSCD-Ex, use the [prepared three-class labels](DATASETS.md) with `--dataset second` or `--dataset lsscd_ex`. Replace the data and prediction paths accordingly.

- The split is a newline-separated list of IDs in `splits/test.txt`. Reference masks live in `labels/<id>.png`.
- Submit exactly one `<id>.png` per split ID in a flat directory. The evaluator checks for missing and unexpected PNGs.
- Each mask must be a 512 × 512 PNG in grayscale or indexed mode. Pixel values or palette indices store class IDs. Do not export rendered RGB maps. Predictions must be valid class IDs at every evaluated pixel.
- All scores, including per-class precision and recall, use the 0–100 scale. Object recall and false positive rate are `null` for empty denominators.

## Pixel scores

The evaluator sums confusion matrices over the entire split. Rows denote reference classes and columns denote predictions. For each class, IoU is TP / (TP + FP + FN) and F1 is 2 TP / (2 TP + FP + FN). A class with zero denominator receives zero. The foreground means `miou` and `mf1` give every class except 0 equal weight.

| Dataset | Class order | Ignored reference codes |
|---|---|---|
| FineTree-CD | No target change, loss to hard surfaces, loss to bare ground, loss to low vegetation, gain | 254, 255 |
| SECOND and LsSCD-Ex | No target change, loss, gain | 255 |

FineTree-CD `loss_iou` merges classes 1–3 in the same five-class confusion matrix. A prediction of bare ground for loss to low vegetation counts as a correct detection of loss but a semantic error. Code 254 stays excluded even though a separately derived binary loss dataset can use it as confirmed loss.

## FineTree-CD patch metrics

1. Mask out ignored pixels. Combine classes 1–3 into one loss mask for each reference and prediction. Extract 8-connected components separately in each patch. Keep objects of at least 25 m² (70 pixels at 0.6 m) on both sides.
2. Allow matches with IoU ≥ 0.30. Compute a one-to-one assignment that maximizes the number of matches, breaking ties by maximum total IoU.
3. After assignment, exclude reference objects touching a patch boundary from both recall counts. Pool reference objects by area in m² using [25, 100), [100, 500), [500, 2,000) and [2,000, ∞). The lower pixel limits are 70, 278, 1,389 and 5,556. The first bin gives `small_recall`. The ratio of total matches to total references gives `object_recall`.
4. Compute `fpr` over patches with valid background pixels and no labeled loss or gain. Divide all predicted foreground pixels, including gain, by the total number of valid pixels on these patches. The object area filter does not apply.

For the reference CanopyMatch test masks, the 600 patches give 80.29% foreground mIoU, 88.85% foreground mF1 and 93.50% merged loss IoU. The small-object count is 192/273, the overall count is 301/440 and the hard-negative FPR is 134,833/46,788,276 (0.288%). These are patch metrics. False alarms per square kilometre require separate continuous-scene predictions.

## Python API

```python
import numpy as np
from metrics import confusion_matrix, scores

y = np.array([[0, 1], [2, 255]])
pred = np.array([[0, 1], [1, 0]])
matrix = confusion_matrix(y, pred, num_classes=3)
print(scores(matrix)["miou"])
```

Run the synthetic regression tests with `python -m unittest discover -s tests -p test_metrics.py`.
