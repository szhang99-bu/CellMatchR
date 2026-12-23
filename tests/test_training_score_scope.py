"""Exercise independent ROI and whole-field validation with one inference per model."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import tifffile

from cellmatchr.retraining import DRAWN_MASK_NAME, _attach_scoring_roi
from cellmatchr.training_report import build_report


class TrainingScoreScopeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.raw = np.full((20, 24), 100, np.uint8)
        self.raw[:, 18:] = 200
        self.labels = np.zeros_like(self.raw)
        self.labels[2:6, 8:14] = 1  # Only one third of this cell is in the ROI.
        self.labels[12:16, 15:18] = 2
        self.labels[7:10, 16:20] = 3
        self.before = np.where(self.labels == 2, 2, 0)
        self.after = np.zeros_like(self.raw)
        self.after[2:6, 8:10] = 1
        self.after[7:10, 16:20] = 3
        self.roi = self.root / DRAWN_MASK_NAME
        tifffile.imwrite(self.roi, (np.indices(self.raw.shape)[1] < 10).astype(np.uint8))
        tifffile.imwrite(self.root / "raw.tif", self.raw)
        tifffile.imwrite(self.root / "mask.tif", self.labels)
        self.example = dict(project=str(self.root), sample="First", raw=str(self.root / "raw.tif"),
                            mask=str(self.root / "mask.tif"), accepted_ids=[1, 2], validated_ids=[1, 2],
                            manual_added_ids=[1, 2], rejected_ids=[3], scoring_roi_path=str(self.roi))

    def report(self, *examples, limited=False):
        result = dict(backend="cellpose", model_path="saved", name="Test", training_sources=[],
                      validation_plan={"mode": "automatic"}, training_samples=[], excluded_keys=[],
                      epochs=3, advanced={}, limit_training_to_roi=limited,
                      training_tiling={"tile_shape": [256, 256], "halo": [16, 16]})
        predictions = []
        for example in examples:
            y0, y1, x0, x1 = example.get("crop", (0, 20, 0, 24))
            predictions.extend([self.before[y0:y1, x0:x1], self.after[y0:y1, x0:x1]])
        with patch("cellmatchr.training_report._predict_mask", side_effect=predictions) as predict:
            path = build_report(self.root, self.root, result, list(examples), "cpsam", "raw_percentile")
        self.assertEqual(predict.call_count, len(predictions))
        self.folder = path.parent
        report = json.loads(path.read_text())
        self.assertNotIn("summary_error", report)
        with (path.parent / "validation_metrics.csv").open(encoding="utf-8-sig") as source:
            self.rows = [row for row in csv.DictReader(source) if row["Metric"] == "F1 score (%)"]
        return report

    def test_full_training_reports_roi_primary_and_companion_whole_scores(self):
        report = self.report(self.example, dict(self.example, sample="Second", crop=(1, 18, 4, 21)))
        self.assertEqual(report["score_scope"], "roi")
        self.assertEqual(report["scoring_warnings"], [])
        primary = report["comparison"]
        self.assertEqual(primary, report["roi_comparison"])
        self.assertEqual(primary["after"]["f1"], 1)
        self.assertEqual(primary["artifact_count"], 0)
        self.assertEqual(primary["validated_cell_count"], 2)
        self.assertEqual(primary["manual_additions"], {"reference_count": 2, "before": 0, "after": 2})
        whole = report["whole_comparison"]
        self.assertEqual(whole["after"]["f1"], 0)
        self.assertEqual(whole["before"]["true_positive"], 2)
        self.assertEqual(whole["artifact_count"], 2)
        self.assertEqual(whole["validated_cell_count"], 4)
        self.assertEqual(whole["manual_additions"], {"reference_count": 4, "before": 2, "after": 0})
        for row in self.rows:
            self.assertEqual((row["After"], row["ROI after"], row["Whole field after"]),
                             ("100.0", "100.0", "0.0"))
        with Image.open(self.folder / "image_1_after.png") as preview:
            self.assertEqual(preview.getpixel((16, 7)), (0, 0, 0))

    def test_discovery_on_whole_crop_preserves_training_scope(self):
        sample = self.root / "Segmentation" / "First"
        sample.mkdir(parents=True)
        imported = self.roi.rename(sample / DRAWN_MASK_NAME)
        example = dict(self.example, seg_run="Segmentation", training_roi_path=None)
        del example["scoring_roi_path"]
        _attach_scoring_roi(example)
        self.assertEqual(example["scoring_roi_path"], str(imported))
        self.assertIsNone(example["training_roi_path"])
        self.assertEqual(self.report(example)["score_scope"], "roi")

    def test_late_missing_boundary_uses_whole_scope_for_every_field(self):
        second = dict(self.example, sample="Second", scoring_roi_path=None,
                      scoring_roi_warning="The slide ROI was missing.")
        report = self.report(self.example, second)
        self.assertEqual(report["score_scope"], "whole")
        self.assertEqual(report["comparison"], report["whole_comparison"])
        self.assertNotIn("roi_comparison", report)
        self.assertTrue(any("Second" in msg for msg in report["scoring_warnings"]))
        first, last = report["validation"]
        self.assertFalse(first["roi_applied"] or last["roi_applied"])
        self.assertEqual(first["after"]["f1"], 0)
        self.assertEqual(first["roi_scores"]["after"]["f1"], 1)
        self.assertEqual(first["artifact_count"], 1)
        self.assertEqual([r["ROI after"] for r in self.rows], ["", "100.0", ""])
        with Image.open(self.folder / "image_1_after.png") as preview:
            self.assertEqual(preview.getpixel((16, 7)), (255, 222, 68))

    def test_invalid_mask_and_patch_missing_the_boundary_warn_and_preserve_metrics(self):
        bad = self.root / "bad" / DRAWN_MASK_NAME
        bad.parent.mkdir()
        tifffile.imwrite(bad, np.ones((1, 1), np.uint8))
        report = self.report(dict(self.example, scoring_roi_path=str(bad)),
                             dict(self.example, sample="Outside", crop=(0, 20, 12, 24)))
        self.assertEqual(report["score_scope"], "whole")
        self.assertEqual(len(report["scoring_warnings"]), 2)
        self.assertTrue(all("roi_scores" not in row for row in report["validation"]))

    def test_roi_only_reference_never_supplies_whole_field_scores(self):
        example = dict(self.example, training_roi_path=str(self.roi), roi_only=True,
                       accepted_ids=[1], validated_ids=[1], rejected_ids=[])
        report = self.report(example, limited=True)
        self.assertEqual(report["score_scope"], "roi")
        self.assertNotIn("whole_comparison", report)
        self.assertNotIn("whole_scores", report["validation"][0])
        self.assertEqual(report["comparison"]["after"]["f1"], 1)
        self.assertTrue(all(row["Whole field after"] == "" for row in self.rows))

    def test_restricted_mixed_inputs_preserve_each_reviewed_scope(self):
        report = self.report(dict(self.example, training_roi_path=str(self.roi)),
                             dict(self.example, sample="Confocal", scoring_roi_path=None), limited=True)
        self.assertEqual(report["score_scope"], "mixed")
        self.assertNotIn("whole_comparison", report)
        self.assertNotIn("roi_comparison", report)
        self.assertEqual([e["roi_applied"] for e in report["validation"]], [True, False])
        self.assertEqual(report["comparison"]["before"]["reference_count"], 3)
        self.assertTrue(report["scoring_warnings"])
