"""CPU metrics for tree cover change predictions. All scores are percentages."""

import numpy as np


LABELS = {
    3: ("no_target_change", "loss", "gain"),
    5: ("no_target_change", "hard_surface", "bare_ground", "low_vegetation", "gain"),
}


def confusion_matrix(target, prediction, num_classes):
    """Count pixels in reference rows and prediction columns, ignoring invalid labels.

    Inputs are equally shaped integer arrays (one image or a batch). Predictions
    must be class IDs on all valid pixels. A model cannot mask out its own errors.
    """
    if num_classes not in LABELS:
        raise ValueError("Expected three or five classes")
    y, p = np.asarray(target), np.asarray(prediction)
    if y.shape != p.shape:
        raise ValueError(f"Shape mismatch: {y.shape} vs {p.shape}")
    if y.dtype.kind not in "iu" or p.dtype.kind not in "iu":
        raise ValueError("Expected integer class IDs")
    valid = y != 255
    if num_classes == 5:
        valid &= y != 254
    if np.any(valid & ((y < 0) | (y >= num_classes))):
        raise ValueError("Reference contains an unknown label")
    if np.any(valid & ((p < 0) | (p >= num_classes))):
        raise ValueError("Prediction outside the class range on valid pixels")
    index = num_classes * y[valid].astype(np.int64) + p[valid].astype(np.int64)
    return np.bincount(index, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def scores(matrix):
    """Score a summed confusion matrix, with equal weight per foreground class."""
    counts = np.asarray(matrix)
    n = len(counts) if counts.ndim == 2 else 0
    if n not in LABELS or counts.shape != (n, n):
        raise ValueError("Expected a 3 by 3 or 5 by 5 confusion matrix")
    if counts.dtype.kind not in "iuf" or not np.isfinite(counts).all():
        raise ValueError("Expected finite numeric pixel counts")
    if np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError("Expected nonnegative integer pixel counts")
    counts = counts.astype(np.int64)
    gt, pred, tp = counts.sum(1), counts.sum(0), counts.diagonal()
    iou = 100.0 * tp / np.maximum(gt + pred - tp, 1)
    f1 = 200.0 * tp / np.maximum(gt + pred, 1)
    # Loss is the interior block of class IDs in both label schemes.
    loss_tp = int(counts[1:-1, 1:-1].sum())
    loss_union = int(gt[1:-1].sum() + pred[1:-1].sum()) - loss_tp
    return {
        "miou": float(iou[1:].mean()),
        "mf1": float(f1[1:].mean()),
        "loss_iou": 100.0 * loss_tp / max(1, loss_union),
        "class_iou": iou.tolist(),
        "accuracy": 100.0 * int(tp.sum()) / max(1, int(gt.sum())),
        "per_class": {
            label: {
                "gt_pixels": int(gt[i]),
                "predicted_pixels": int(pred[i]),
                "precision": 100.0 * int(tp[i]) / max(1, int(pred[i])),
                "recall": 100.0 * int(tp[i]) / max(1, int(gt[i])),
                "iou": float(iou[i]),
                "f1": float(f1[i]),
            }
            for i, label in enumerate(LABELS[n])
        },
        "matrix_gt_rows": counts.tolist(),
    }
