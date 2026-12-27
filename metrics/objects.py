"""FineTree-CD patch metrics for 0.6 m imagery, including one-to-one loss recall."""

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment


# Each 0.6 m pixel covers 0.36 square metres. Round lower bounds upward.
MIN_SIZE = 70
BREAKS = (278, 1389, 5556)
BINS = ("25_100", "100_500", "500_2000", "2000_plus")


def _components(mask):
    labels, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    keep = np.flatnonzero(sizes >= MIN_SIZE)
    keep = keep[keep > 0]
    at_edge = np.zeros(n + 1, dtype=bool)
    at_edge[labels[[0, -1], :]] = True
    at_edge[labels[:, [0, -1]]] = True
    lut = np.full(n + 1, -1, dtype=np.int32)
    lut[keep] = np.arange(len(keep))
    return lut[labels], sizes[keep], at_edge[keep]


def _match(reference, prediction):
    """Return the indices of matched reference objects, including border objects."""
    ref, ref_sizes, _ = reference
    pred, pred_sizes, _ = prediction
    overlap = (ref >= 0) & (pred >= 0)
    if not overlap.any():
        return np.empty(0, dtype=int)
    pairs = ref[overlap].astype(np.int64) * len(pred_sizes) + pred[overlap]
    keys, intersection = np.unique(pairs, return_counts=True)
    i, j = np.divmod(keys, len(pred_sizes))
    union = ref_sizes[i] + pred_sizes[j] - intersection
    # Exactly 0.30 IoU qualifies. Keep threshold decisions in integer arithmetic.
    ok = 10 * intersection >= 3 * union
    if not ok.any():
        return np.empty(0, dtype=int)
    refs, rows = np.unique(i[ok], return_inverse=True)
    preds, cols = np.unique(j[ok], return_inverse=True)
    weights = np.zeros((len(refs), len(preds)))
    # The bonus dominates any possible difference in total IoU. Maximize
    # cardinality first, then the sum of IoUs among assignments of that size.
    bonus = min(weights.shape) + 1
    weights[rows, cols] = bonus + intersection[ok] / union[ok]
    row, col = linear_sum_assignment(weights, maximize=True)
    return refs[row[weights[row, col] > 0]]


def _rate(hits, total):
    return 100.0 * int(hits) / int(total) if total else None


class PatchMetrics:
    """Accumulate per-patch object counts and hard-negative pixel totals."""

    def __init__(self):
        self.hits = np.zeros(4, dtype=np.int64)
        self.references = np.zeros(4, dtype=np.int64)
        self.negative_patches = self.negative_fp = self.negative_valid = 0

    def add(self, target, prediction, matrix):
        """Add one validated 2-D mask pair and its 5 by 5 confusion matrix."""
        if matrix[1:].sum() == 0 and matrix[0].sum() > 0:
            self.negative_patches += 1
            self.negative_fp += int(matrix[0, 1:].sum())
            self.negative_valid += int(matrix[0].sum())
        if matrix[1:4].sum() == 0:
            return
        reference = _components((target >= 1) & (target <= 3))
        _, sizes, at_edge = reference
        if not len(sizes):
            return
        predicted = _components((prediction >= 1) & (prediction <= 3) & (target < 5))
        matched = _match(reference, predicted)
        # Border objects take part in the assignment, but their true extent
        # is unknown. Remove them from numerator and denominator only here.
        good = matched[~at_edge[matched]]
        bins = np.searchsorted(BREAKS, sizes, side="right")
        self.references += np.bincount(bins[~at_edge], minlength=4)
        self.hits += np.bincount(bins[good], minlength=4)

    def summary(self):
        return {
            "small_recall": _rate(self.hits[0], self.references[0]),
            "object_recall": _rate(self.hits.sum(), self.references.sum()),
            "object_bins_m2": {
                name: {"hits": int(h), "references": int(r), "recall": _rate(h, r)}
                for name, h, r in zip(BINS, self.hits, self.references)
            },
            "fpr": _rate(self.negative_fp, self.negative_valid),
            "negative_patches": self.negative_patches,
            "negative_fp": self.negative_fp,
            "negative_valid": self.negative_valid,
        }
