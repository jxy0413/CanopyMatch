"""Regression tests for the CPU evaluator, using only synthetic arrays."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from evaluate import evaluate
from metrics import confusion_matrix, scores
from metrics.objects import PatchMetrics


class PixelMetricsTests(unittest.TestCase):
    def test_reference_rows_and_merged_loss(self):
        target = [0, 1, 2, 3, 4, 254, 255]
        pred = [0, 2, 2, 3, 4, 1, 255]
        matrix = confusion_matrix(target, pred, 5)
        self.assertEqual(matrix.sum(), 5)
        self.assertEqual(matrix[1, 2], 1)
        result = scores(matrix)
        self.assertEqual(result["loss_iou"], 100)
        self.assertEqual(result["miou"], 62.5)
        self.assertAlmostEqual(result["mf1"], 100 * 2 / 3)
        json.dumps(result, allow_nan=False)

    def test_three_class(self):
        result = scores(confusion_matrix([0, 1, 1, 2], [0, 1, 2, 2], 3))
        self.assertEqual(result["loss_iou"], 50)
        self.assertEqual(result["miou"], 50)
        self.assertAlmostEqual(result["mf1"], 100 * 2 / 3)

    def test_invalid_prediction_cannot_remove_reference(self):
        with self.assertRaises(ValueError):
            confusion_matrix([0], [255], 5)
        with self.assertRaises(ValueError):
            confusion_matrix([254], [0], 3)
        with self.assertRaises(ValueError):
            confusion_matrix([2], [[2]], 3)


def patch_scores(y, p):
    metrics = PatchMetrics()
    metrics.add(y, p, confusion_matrix(y, p, 5))
    return metrics.summary()


class ObjectMetricsTests(unittest.TestCase):
    def test_filters_and_connectivity(self):
        target = np.zeros((80, 80), np.uint8)
        target[:10, :10] = 1      # Border
        target[12:19, 20:30] = 2  # 70 px
        target[20:23, 20:43] = 3  # 69 px
        target[30:35, 20:27] = 2  # Touches the next component diagonally
        target[35:40, 27:34] = 1
        result = patch_scores(target, target)
        self.assertEqual(result["object_bins_m2"]["25_100"]["references"], 2)
        self.assertEqual(result["small_recall"], 100.0)
        self.assertIsNone(result["fpr"])

    def test_one_prediction_can_match_only_one_object(self):
        target = np.zeros((40, 60), np.uint8)
        target[10:20, 10:20] = 2
        target[10:20, 22:32] = 3
        pred = target.copy()
        pred[10:20, 20:22] = 1
        self.assertEqual(patch_scores(target, pred)["small_recall"], 50.0)

    def test_border_included_in_assignment_first(self):
        target = np.zeros((40, 60), np.uint8)
        target[10:20, :16] = 2
        target[10:20, 18:28] = 1
        pred = target.copy()
        pred[10:20, 16:18] = 2
        result = patch_scores(target, pred)
        # The larger edge object wins the only prediction and is then excluded.
        self.assertEqual(result["object_bins_m2"]["25_100"]["references"], 1)
        self.assertEqual(result["small_recall"], 0.0)

    def test_iou_threshold_inclusive(self):
        target = np.zeros((35, 40), np.uint8)
        target[5:15, 5:35] = 3
        pred = np.zeros_like(target)
        pred[5:15, 5:14] = 1
        self.assertEqual(patch_scores(target, pred)["object_recall"], 100.0)
        pred[5, 5] = 0
        self.assertEqual(patch_scores(target, pred)["object_recall"], 0.0)

    def test_fpr_includes_gain_and_tiny_false_positives(self):
        y = np.array([[0, 0, 0], [0, 254, 255]])
        p = np.array([[0, 1, 4], [0, 1, 3]])
        result = patch_scores(y, p)
        self.assertEqual(result["fpr"], 50)
        self.assertIsNone(result["small_recall"])
        y[0, 0] = 4
        self.assertIsNone(patch_scores(y, p)["fpr"])


class EvaluatorTests(unittest.TestCase):
    def test_png_inventory_and_scores(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("splits", "labels", "predictions"):
                (root / name).mkdir()
            (root / "splits/test.txt").write_text("example\n", encoding="utf-8")
            image = Image.fromarray(np.zeros((512, 512), np.uint8))
            image.save(root / "labels/example.png")
            pred = root / "predictions"
            with self.assertRaises(ValueError):
                evaluate(root, pred, "finetree", "test")
            image.save(pred / "example.png")
            result = evaluate(root, pred, "finetree", "test")
            self.assertEqual(result["negative_valid"], 512 * 512)
            self.assertEqual(result["fpr"], 0.0)
            json.dumps(result, allow_nan=False)
            image.save(pred / "unexpected.png")
            with self.assertRaises(ValueError):
                evaluate(root, pred, "finetree", "test")


if __name__ == "__main__":
    unittest.main()
